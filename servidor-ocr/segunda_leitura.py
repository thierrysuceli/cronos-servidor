r"""Segunda opiniao no japones: um leitor de fala inteira le o recorte da fala de novo e serve para tirar do
texto do OCR o furigana que ficou grudado na coluna ("よろいざ鎧坂さんが", "かいわたしの視界が", "ル・ヒー中回復").

Leitores (o primeiro que estiver em modelos/ e usado; sem nenhum, nao faz nada):
  1. manga-ocr-base-CPT-flex (muscgab; ONNX fp16 de hon-lu/manga-ocr-base-CPT-flex-onnx-fp16), 111M,
     licenca CC BY-NC-SA 4.0 (uso nao comercial). Codificador na placa Intel (OpenVINO, ~40 ms) ou no
     processador (~200 ms); decodificador no processador. ~0,25-0,5 s por recorte.
  2. Baberu OCR v1.2 (genshiai-daichi/baberu-ocr), 115M, Apache-2.0. Processador, ~0,5 s por recorte.
Medido em 58 paginas japonesas: o PP-OCRv6 de manga acerta kanji raro (鎧, 盾, 魂魄) que o Baberu erra; o
CPT-flex acerta os mesmos kanji e le a fala sem furigana. Por isso a segunda leitura nunca substitui o texto:
so tira as sequencias de kana que ela nao tem, e so quando o resto das duas leituras bate (11 de 11 trocas
certas, 0 erradas nas paginas de teste). Roda so nas falas suspeitas, no maximo MAX_POR_PAGINA.
"""
from __future__ import annotations

import difflib
import json
import math
import re
import threading
import unicodedata
from pathlib import Path

import cv2
import numpy as np

PASTA = Path(__file__).parent / "modelos"
CPT = PASTA / "manga_ocr_cpt"
BABERU = PASTA / "baberu"
CONF_SUSPEITA = 0.95   # abaixo disto a fala e relida
MAX_POR_PAGINA = 4     # teto de releituras por pagina
MAX_LETRAS = 60        # fala longa (creditos, posfacio): os leitores de fala inventam texto; nao rele

_leitor = None
_falhou = False
_trava = threading.Lock()


# ---------------------------------------------------------------- manga-ocr-base-CPT-flex
_N, _PATCH = 196, 16


def _grade(h: int, w: int):
    """Maior escala com ceil(h*s/16)*ceil(w*s/16) <= 196 (igual ao manga_ocr_cpt/preprocess.py)."""
    lo, hi = 1e-4, 1000.0
    for _ in range(60):
        meio = (lo + hi) / 2
        if math.ceil(h * meio / _PATCH) * math.ceil(w * meio / _PATCH) <= _N:
            lo = meio
        else:
            hi = meio
    return lo, math.ceil(h * lo / _PATCH), math.ceil(w * lo / _PATCH)


def _cubica(saida: int, entrada: int = 14, a: float = -0.75) -> np.ndarray:
    """Redimensionamento bicubico do torch (align_corners=False, borda presa) como matriz [saida, entrada]."""
    w = np.zeros((saida, entrada))
    esc = entrada / saida
    for i in range(saida):
        x = esc * (i + 0.5) - 0.5
        x0 = math.floor(x)
        t = x - x0
        ks = [((a * (t + 1) - 5 * a) * (t + 1) + 8 * a) * (t + 1) - 4 * a, ((a + 2) * t - (a + 3)) * t * t + 1,
              ((a + 2) * (1 - t) - (a + 3)) * (1 - t) * (1 - t) + 1,
              ((a * (2 - t) - 5 * a) * (2 - t) + 8 * a) * (2 - t) - 4 * a]
        for k in range(4):
            w[i, min(max(x0 - 1 + k, 0), entrada - 1)] += ks[k]
    return w


class _CPTFlex:
    nome = "manga-ocr-base-CPT-flex"

    def __init__(self):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4  # nao toma o processador todo (limpeza/LaMa rodam junto)
        mk = lambda f: ort.InferenceSession(str(CPT / f), so, providers=["CPUExecutionProvider"])
        self.cross, self.passo = mk("ocr-decoder-cross.fp16.onnx"), mk("ocr-decoder-step.fp16.onnx")
        self.vocab = (CPT / "vocab.txt").read_text(encoding="utf-8").split("\n")
        self.pesos: dict = {}
        self.intel = None
        try:  # codificador (a parte pesada) na placa Intel, como o detector de baloes
            import openvino as ov
            core = ov.Core()
            dev = next(d for d in core.available_devices
                       if d.startswith("GPU") and "iGPU" in core.get_property(d, "FULL_DEVICE_NAME"))
            m = core.read_model(str(CPT / "ocr-encoder.fp16.onnx"))
            m.reshape({"patches": [1, 196, 768], "patch_mask": [1, 196], "position_weights": [1, 196, 196]})
            cache = str(Path(__file__).parent / "cache_openvino")
            self.intel = core.compile_model(m, dev, {"PERFORMANCE_HINT": "LATENCY", "CACHE_DIR": cache}
                                            ).create_infer_request()
        except Exception:
            self.cpu = mk("ocr-encoder.fp16.onnx")
        self.onde = "Intel + processador" if self.intel is not None else "processador"

    def _pos(self, gh: int, gw: int) -> np.ndarray:
        if (gh, gw) not in self.pesos:
            m = np.zeros((_N, _N), np.float32)
            if (gh, gw) == (14, 14):
                m[np.arange(_N), np.arange(_N)] = 1
            else:
                m[:gh * gw] = np.einsum("ia,jb->ijab", _cubica(gh), _cubica(gw)).reshape(gh * gw, _N)
            self.pesos[(gh, gw)] = m
        return self.pesos[(gh, gw)]

    def __call__(self, rec_bgr: np.ndarray) -> str:
        cinza = cv2.cvtColor(rec_bgr, cv2.COLOR_BGR2GRAY)
        h, w = cinza.shape
        s, gh, gw = _grade(h, w)
        rw, rh = max(1, min(gw * _PATCH, round(w * s))), max(1, min(gh * _PATCH, round(h * s)))
        from PIL import Image  # mesmo redimensionamento do treino (bilinear do Pillow, com antisserrilhado)
        peq = np.asarray(Image.fromarray(cinza).resize((rw, rh), Image.Resampling.BILINEAR), np.uint8)
        borda = np.concatenate([peq[0], peq[-1], peq[:, 0], peq[:, -1]])
        tela = np.full((gh * _PATCH, gw * _PATCH), np.median(borda), np.uint8)
        tela[:rh, :rw] = peq
        arr = np.repeat(((tela.astype(np.float32) / 255.0 - 0.5) / 0.5)[..., None], 3, axis=2)
        n = gh * gw
        P = np.zeros((1, _N, 768), np.float32)
        P[0, :n] = arr.reshape(gh, _PATCH, gw, _PATCH, 3).transpose(0, 2, 4, 1, 3).reshape(n, -1)
        V = np.zeros((1, _N), np.float32)
        V[0, :n] = 1
        ent = {"patches": P, "patch_mask": V, "position_weights": self._pos(gh, gw)[None]}
        if self.intel is not None:
            self.intel.infer(ent)
            mem = np.array(self.intel.get_output_tensor(0).data, np.float32)
        else:
            mem = self.cpu.run(None, ent)[0]
        ck, cv = self.cross.run(None, {"encoder_hidden_states": mem})
        mm = np.concatenate([[1.0], V[0]])[None].astype(np.float32)
        pk = np.zeros((2, 1, 12, 0, 64), np.float32)
        pv = pk
        tok, saida = 2, []  # 2 = [CLS] (inicio), 3 = [SEP] (fim)
        for t in range(65):
            lg, pk, pv = self.passo.run(None, {"input_ids": np.array([[tok]], np.int64),
                                               "position_ids": np.array([[t]], np.int64), "past_k": pk,
                                               "past_v": pv, "cross_k": ck, "cross_v": cv, "memory_mask": mm})
            tok = int(lg[0].argmax())
            if tok == 3:
                break
            saida.append(tok)
        return "".join(self.vocab[i] for i in saida if 5 <= i < len(self.vocab))


# ---------------------------------------------------------------- Baberu OCR
class _Baberu:
    nome = "Baberu OCR"
    onde = "processador"
    _MEDIA = np.array([0.485, 0.456, 0.406], np.float32)
    _DESVIO = np.array([0.229, 0.224, 0.225], np.float32)
    _PASSADO = [f"past_k{i}" for i in range(6)] + [f"past_v{i}" for i in range(6)]

    def __init__(self):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        mk = lambda f: ort.InferenceSession(str(BABERU / f), so, providers=["CPUExecutionProvider"])
        self.vis, self.pre, self.stp = mk("vision_int4.onnx"), mk("decoder_prefill_int8.onnx"), mk("decoder_step_int8.onnx")
        letras = json.loads((BABERU / "vocab.json").read_text(encoding="utf-8"))
        self.ids = {i + 4: c for i, c in enumerate(letras)}
        self.conteudo = {i + 4 for i, c in enumerate(letras)
                         if len(c) == 1 and c not in "ーｰ〜~" and unicodedata.category(c)[0] in "LN"}

    def __call__(self, rec_bgr: np.ndarray) -> str:
        """Decodificacao igual a publicada: gulosa, repeticao 1.2, no maximo 12 letras iguais seguidas (16 simbolo)."""
        rgb = cv2.cvtColor(cv2.resize(rec_bgr, (224, 224), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
        x = ((rgb.astype(np.float32) / 255.0 - self._MEDIA) / self._DESVIO).transpose(2, 0, 1)[None]
        vis = self.vis.run(["vision_embeds"], {"pixel_values": x})[0]
        out = self.pre.run(None, {"vision_embeds": vis, "input_ids": np.array([[1]], np.int64)})
        logits, passado = out[0][0, -1].astype(np.float64), out[1:]
        vistos, toks, pos = {1}, [], vis.shape[1] + 1
        for _ in range(256):
            for t in vistos:
                v = logits[t]
                logits[t] = v * 1.2 if v < 0 else v / 1.2
            ult = toks[-1] if toks else 0
            teto = 12 if ult in self.conteudo else 16 if ult > 3 else 0
            if teto:
                seguidas = 0
                for t in reversed(toks):
                    if t != ult:
                        break
                    seguidas += 1
                if seguidas >= teto:
                    logits[ult] = -np.inf
            prox = int(np.argmax(logits))
            if prox == 2:
                break
            toks.append(prox)
            vistos.add(prox)
            feed = {"input_ids": np.array([[prox]], np.int64), "position_ids": np.array([[pos]], np.int64)}
            feed.update(dict(zip(self._PASSADO, passado)))
            out = self.stp.run(None, feed)
            logits, passado = out[0][0, -1].astype(np.float64), out[1:]
            pos += 1
        return "".join(self.ids.get(t, "") for t in toks)


def _carregar():
    global _leitor, _falhou
    if _leitor is not None or _falhou:
        return _leitor
    with _trava:
        if _leitor is not None or _falhou:
            return _leitor
        erros = []
        for classe, pasta, arqs in ((_CPTFlex, CPT, ("ocr-encoder.fp16.onnx", "ocr-decoder-cross.fp16.onnx",
                                                     "ocr-decoder-step.fp16.onnx", "vocab.txt")),
                                    (_Baberu, BABERU, ("vision_int4.onnx", "decoder_prefill_int8.onnx",
                                                       "decoder_step_int8.onnx", "vocab.json"))):
            try:
                if not all((pasta / a).exists() for a in arqs):
                    raise FileNotFoundError(pasta)
                _leitor = classe()
                print(f"Segunda leitura do japones: {_leitor.nome} ({_leitor.onde})", flush=True)
                return _leitor
            except Exception as e:
                erros.append(f"{classe.__name__}: {e}")
        _falhou = True
        print(f"Segunda leitura do japones desligada ({'; '.join(erros)})", flush=True)
    return _leitor


def disponivel() -> bool:
    return _carregar() is not None


# ---------------------------------------------------------------- regra de troca
_KANA = re.compile(r"^[ぁ-ゖァ-ヺー・･ｦ-ﾟ]+$")
_PARENTESE = re.compile(r"\([^()]*\)")
# kana logo antes de kanji no comeco da coluna/frase: forma tipica do furigana grudado ("じぶん自分")
_GRUDADO = re.compile(r"(^|[、。!?！？…\s」』])[ぁ-ゖ]{2,}[㐀-鿿々]")


def _norm(c: str) -> str:
    return unicodedata.normalize("NFKC", c)


def limpar_com_segunda(texto: str, segunda: str) -> str | None:
    """Tira do texto do OCR as sequencias de kana que a segunda leitura nao tem (furigana grudado), mantendo
    o resto (kanji do OCR, leituras entre parenteses). None = nada a mudar ou as leituras nao batem."""
    fora = []  # posicoes fora dos parenteses (as leituras que juntar_furigana pos ficam como estao)
    p = 0
    for m in _PARENTESE.finditer(texto):
        fora += range(p, m.start())
        p = m.end()
    fora += range(p, len(texto))
    # so letras/numeros contam (pontuacao varia entre os leitores); o "・" do furigana ("ミドル・ヒール") tambem
    sinal = lambda c: unicodedata.category(c)[0] in "LN" or c in "・･"
    a_pos = [i for i in fora if sinal(_norm(texto[i])[:1] or " ")]
    a = "".join(_norm(texto[i])[:1] for i in a_pos)
    b = "".join(c for c in _norm(segunda) if sinal(c) and c not in "・･")
    if len(a) < 2 or len(b) < 2:
        return None
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    casadas = sum(bl.size for bl in sm.get_matching_blocks())
    tirar = []
    for op, i1, i2, _, _ in sm.get_opcodes():
        trecho = a[i1:i2]
        if op != "delete" or not _KANA.match(trecho) or i2 - i1 > 6:
            continue
        # furigana tem pelo menos 2 kana de verdade ("ー" sozinho e o travessao da fala); trecho que a segunda
        # leitura tem em outro lugar e so ordem diferente das colunas, nao sobra
        if len(re.sub(r"[ー・･]", "", trecho)) < 2 or re.sub(r"[・･]", "", trecho) in b:
            continue
        tirar += a_pos[i1:i2]
    if not tirar:
        return None
    # o resto tem que bater: quase tudo do OCR (fora o que sai) e da segunda leitura casado
    if casadas < 0.8 * (len(a) - len(tirar)) or casadas < 0.7 * len(b):
        return None
    tirar_set = set(tirar)
    novo = "".join(c for i, c in enumerate(texto) if i not in tirar_set)
    # leitura entre parenteses que ficou sem kanji antes (de um furigana que saiu) tambem sai
    novo = re.sub(r"(^|[^㐀-鿿々〆ヶ])\([ぁ-ゖァ-ヺー・]{1,3}\)", r"\1", novo)
    if min(tirar) == min(a_pos):  # saiu o comeco: nao deixa uma virgula solta na frente
        novo = novo.lstrip("、，,・ ")
    return novo if novo != texto and novo.strip() else None


def suspeita(ln: dict) -> bool:
    t = _PARENTESE.sub("", ln["texto"])
    if len(t) > MAX_LETRAS or len(t) < 2:
        return False
    return ln["confianca"] < CONF_SUSPEITA or "・" in t or bool(_GRUDADO.search(t))


def revisar_ja(img: np.ndarray, linhas: list[dict]) -> int:
    """Rele as falas suspeitas (ja juntadas em colunas) e tira o furigana grudado. Devolve quantas mudaram.
    Recorte = caixa da fala com uma folga; fala deitada larga demais nao entra."""
    try:
        leitor = _carregar()
        if leitor is None:
            return 0
        H, W = img.shape[:2]
        alvo = sorted((ln for ln in linhas if suspeita(ln)), key=lambda ln: ln["confianca"])[:MAX_POR_PAGINA]
        mudou = 0
        for ln in alvo:
            p = np.asarray(ln["caixa"], np.float32)
            x1, y1, x2, y2 = p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
            if x2 - x1 > 4 * (y2 - y1):
                continue
            f = 0.08 * max(x2 - x1, y2 - y1) + 4
            x1, y1, x2, y2 = int(max(0, x1 - f)), int(max(0, y1 - f)), int(min(W, x2 + f)), int(min(H, y2 + f))
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            with _trava:
                segunda = leitor(img[y1:y2, x1:x2])
            novo = limpar_com_segunda(ln["texto"], segunda or "")
            if novo:
                ln["texto"] = novo
                mudou += 1
        return mudou
    except Exception as e:
        print(f"Segunda leitura falhou nesta pagina: {e}", flush=True)
        return 0
