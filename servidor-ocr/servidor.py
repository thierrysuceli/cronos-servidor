r"""
Servidor de OCR do Fork Nox: le o texto de uma pagina na placa de video e devolve na hora.

Ligar:  Ligar-Servidor-OCR.bat (fechar a janela desliga)
Usar:   POST /ocr?lang=en   corpo = bytes da imagem (jpg/png/webp)
        cabecalho  Authorization: Bearer <senha de senha.txt>
        resposta   {"largura", "altura", "linhas": [{"caixa": [[x,y]x4], "texto", "confianca", "balao"}],
                    "baloes": [{"caixa": [x1,y1,x2,y2], "contorno": [[x,y]...], "confianca", "fundo", "texto"}],
                    "remendos": [{"caixa": [x,y,largura,altura], "png": base64}], "ms"}
                   "balao" = indice em "baloes" onde fica o centro da linha (null = texto fora de balao)
                   "fundo"/"texto" = cores do balao (#rrggbb); "remendos" = pedacos da pagina ja sem o texto
                   em cada linha (limpeza.estilo_linhas / estilo_fonte.py): "cor" da letra; "contorno" +
                   "contorno_px" (grossura na pagina original) so se for contorno de verdade; "cor_topo"/"cor_base"
                   so em letra com degrade; "fonte_estilo": normal|grito|sfx|narracao|manuscrita
                   "legenda": true (so nas linhas assim; ausente = false) = titulo/logo/onomatopeia de letra enorme
                   fora de balao que nao da para apagar limpo (em cima de desenho/textura, ou que o detector de
                   letras nao reconhece): o servidor NAO apaga a linha (nenhum remendo cobre ela) e o app deve
                   mostrar a traducao como legenda pequena, sem apagar o original (limpeza._marcar_legendas)
                   "layout": "pronto" | "pendente" | "off"  -- layout da pagina (RF-DETR, layout_rf.py), que fica
                   pronto ~2 s depois em segundo plano. "pendente" vem com "refino_id": pedir a pagina de novo
                   em GET /refino/<refino_id>. So com "pronto" vem tambem:
                     "quadros": [[x1,y1,x2,y2], ...] na ordem de leitura; em cada linha "quadro" (indice em
                     "quadros"; ausente = fora de quadro), "ordem" (ordem de leitura da linha na pagina, 0..n-1)
                     e "tipo": "sfx" (linha dentro de uma onomatopeia)
                   ?leitura=rtl|ltr (opcional) = sentido dos quadros; sem ele, rtl so para lang=ja
        GET /refino/<refino_id>?lang=en  (mesma senha do /ocr) -> {"estado": "pendente"} enquanto o layout nao
                   fica pronto (perguntar de novo em ~1 s); depois o mesmo JSON do /ocr, com "layout": "pronto".
                   404 = a pagina ja saiu da memoria do servidor (desistir; a pagina que ja esta na tela vale)
        GET /saude  -> {"ok": true, "remoto": true/false, "layout", "layout_fila", ...}  (sem senha; o app usa
                   para saber se o PC esta ligado)
        POST /parear  cabecalho Authorization: Bearer <senha de 6 numeros>  (so em casa; pelo tunel = 403)
                   -> {"chave", "canal", "enderecos": [url...]}
Fora de casa:  /ocr pelo tunel so aceita "Bearer <chave>" (a senha curta da 401). O endereco do tunel
        (https://...trycloudflare.com) sai cifrado em https://ntfy.sh/<canal>; veja remoto.py.
Idiomas (os mesmos do app): en, zh, ja (PP-OCRv6 Small) e ko (detector v6 + leitor coreano v5).
Baloes: modelo YOLO11 de segmentacao treinado no Manga109 (modelos/bolhas_manga109.onnx).
"""
import asyncio
import os
import queue
import re
import secrets
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

import provedores  # NVIDIA (CUDA) -> outra placa (DirectML) -> processador

provedores.modo()  # carrega o CUDA/cuDNN instalados via pip, se for NVIDIA

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Query, Request
from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR

from baloes import DetectorBaloes
from limpeza import estilo_linhas, limpar, separar_baloes, tipo_balao
import layout_rf
import layout_uso
import estilo_fonte
import segunda_leitura
import remoto
import texto_ctd


SINTETICOS = os.environ.get("EXP_SINTETICOS", "0") != "0"  # EXPERIMENTAL

AQUI = Path(__file__).resolve().parent
PORTA = int(os.environ.get("OCR_PORTA", "8777"))
# aceita o celular por padrao (Wi-Fi de casa ou Tailscale); OCR_SO_PC=1 = so este PC (emulador por 10.0.2.2)
HOST = "127.0.0.1" if os.environ.get("OCR_SO_PC") == "1" else "0.0.0.0"
FILAS = 2               # 2 leituras ao mesmo tempo na placa: medido 0,43 s/pagina (3 nao ganha nada)
ALTURA_PEDACO = 1000    # tiras de webtoon lidas em pedacos de altura fixa, em tamanho cheio
SOBREPOSICAO = 160
MAX_BYTES = 30 * 2**20

ARQ_SENHA = AQUI / "senha.txt"  # pode trocar por qualquer senha sua (edite o arquivo e religue)
_antiga = ARQ_SENHA.read_text(encoding="utf-8").strip() if ARQ_SENHA.exists() else ""
_marca = ARQ_SENHA.with_suffix(".curta")  # existe = a senha ja e a curta (ou uma escolhida por voce): nao mexe
if not _antiga or (not _marca.exists() and len(_antiga) >= 20):
    # senha curta de 6 numeros (a antiga gerada sozinha tinha 24 letras dificeis de digitar no celular);
    # protegida contra chute: depois de 8 erros o aparelho fica bloqueado por 15 minutos
    _antiga = f"{secrets.randbelow(10**6):06d}"
    ARQ_SENHA.write_text(_antiga, encoding="utf-8")
    _marca.write_text("1", encoding="utf-8")
SENHA = _antiga
ERROS_MAX, BLOQUEIO_S = 8, 15 * 60
_erros: dict[str, list[float]] = {}
# acesso de fora de casa: chave longa (vale de qualquer lugar) e canal do ntfy.sh onde sai o endereco do tunel.
# O celular recebe os dois uma vez, em casa (POST /parear com a senha de 6 numeros). Nunca aparecem na tela.
CHAVE = remoto.segredo(AQUI / "chave.txt", lambda: secrets.token_urlsafe(32))
CANAL = remoto.segredo(AQUI / "canal.txt", lambda: "nox-" + secrets.token_hex(12))
_tunel: "remoto.Tunel | None" = None  # so o __main__ liga (importar este arquivo nao abre tunel)


def criar_motor(idioma: str) -> RapidOCR:
    p = {"Global.use_cls": False, "Global.log_level": "error", **provedores.params_rapidocr(),
         "Det.engine_type": EngineType.ONNXRUNTIME, "Det.ocr_version": OCRVersion.PPOCRV6,
         "Det.model_type": ModelType.SMALL, "Det.lang_type": LangDet.EN,
         # deteccao mais sensivel: pega linhas com contorno/letra estilizada sobre desenho que o padrao
         # (0.3 / 0.5 / 1.6) perdia ("COULD TALK TO", "I'LL SAVE", "NOWWWW!!" nos testes)
         "Det.thresh": 0.2, "Det.box_thresh": 0.35, "Det.unclip_ratio": 1.8,
         "Rec.engine_type": EngineType.ONNXRUNTIME}
    manga_ja = AQUI / "modelos" / "manga_ja"
    if idioma in ("ja", "en") and (manga_ja / "manga_rec.onnx").exists():
        # japones e ingles: PP-OCRv6 retreinado em manga (Manga109; texto vertical, furigana, letra de manga).
        # No ingles de manga leu melhor ("perfectly", "If you're", "I definitely", "WILL HE") e em webtoon empatou
        p.update({"Det.model_path": str(manga_ja / "manga_det.onnx"),
                  "Det.thresh": 0.15, "Det.box_thresh": 0.25, "Det.unclip_ratio": 1.4,
                  "Rec.ocr_version": OCRVersion.PPOCRV6, "Rec.model_type": ModelType.SMALL,
                  "Rec.model_path": str(manga_ja / "manga_rec.onnx"),
                  "Rec.rec_keys_path": str(manga_ja / "ppocrv6_dict.txt")})
    elif idioma == "ko":
        p.update({"Rec.ocr_version": OCRVersion.PPOCRV5, "Rec.model_type": ModelType.MOBILE,
                  "Rec.lang_type": LangRec.KOREAN})
    else:  # o modelo v6 "multi" cobre ingles, chines, japones e linguas latinas
        p.update({"Rec.ocr_version": OCRVersion.PPOCRV6, "Rec.model_type": ModelType.SMALL,
                  "Rec.lang_type": LangRec.EN})
    return RapidOCR(params=p)


IDIOMAS = {"en": "en", "zh": "multi", "ja": "ja", "ko": "ko", "multi": "multi"}
_pools: dict[str, queue.Queue] = {}


def pool(idioma: str) -> queue.Queue:
    """Cria os motores de um idioma na primeira vez que ele e pedido."""
    chave = {"ko": "ko", "ja": "manga", "en": "manga"}.get(idioma, "multi")
    if chave not in _pools:
        q = queue.Queue()
        for _ in range(FILAS):
            q.put(criar_motor(idioma))
        _pools[chave] = q
    return _pools[chave]


def ler(motor: RapidOCR, img: np.ndarray) -> list[dict]:
    """OCR em pedacos de altura fixa; cada linha fica com o pedaco onde esta o seu centro."""
    h = img.shape[0]
    linhas = []
    pedacos = []
    for topo in range(0, max(1, h - SOBREPOSICAO), ALTURA_PEDACO - SOBREPOSICAO):
        topo = min(topo, max(0, h - ALTURA_PEDACO))  # o ultimo pedaco e puxado para cima
        if not pedacos or topo > pedacos[-1][0]:
            pedacos.append((topo, min(h, topo + ALTURA_PEDACO)))
    for i, (topo, fim) in enumerate(pedacos):
        # cada linha fica so com um pedaco: o corte e no meio da sobreposicao REAL entre vizinhos
        zona_ini = (pedacos[i - 1][1] + topo) / 2 if i > 0 else 0
        zona_fim = (fim + pedacos[i + 1][0]) / 2 if i + 1 < len(pedacos) else h + 1
        r = motor(img[topo:fim], use_det=True, use_cls=False, use_rec=True)
        if r.boxes is None:
            continue
        for caixa, texto, conf in zip(r.boxes, r.txts, r.scores):
            pts = [[round(float(x), 1), round(float(y) + topo, 1)] for x, y in caixa]
            cy = sum(p[1] for p in pts) / 4
            if zona_ini <= cy < zona_fim:
                linhas.append({"caixa": pts, "texto": texto, "confianca": round(float(conf), 4)})
    _reler_deitadas(motor, img, linhas)
    return linhas


_KANA = re.compile(r"^[぀-ヿー・･-ﾟ]+$")
_KANJI = re.compile(r"[㐀-䶿一-鿿豈-﫿々〆〇ヶ]")


def _letras_cobertas(texto: str, ini: float, fim: float, a: float, b: float) -> tuple[int, int] | None:
    """Letras da linha principal (de a ate b, letras do mesmo tamanho) que ficam no trecho ini..fim do
    furigana: as que tem o centro dentro dele; se nenhuma, a que mais encosta. Devolve (primeira, ultima+1)."""
    n = len(texto)
    if n == 0 or b <= a:
        return None
    passo = (b - a) / n
    dentro = [k for k in range(n) if ini <= a + (k + 0.5) * passo <= fim]
    if not dentro:
        enc = [min(fim, a + (k + 1) * passo) - max(ini, a + k * passo) for k in range(n)]
        k = int(np.argmax(enc))
        if enc[k] <= 0:
            return None
        dentro = [k]
    return dentro[0], dentro[-1] + 1


def juntar_furigana(linhas: list[dict]) -> list[dict]:
    """Japones: furigana (letrinhas de leitura ao lado do kanji, "だいじょうぶ" ao lado de "大丈夫") nao e
    fala separada. Entra na caixa da linha principal (para ser apagado junto). Se as letras que ele cobre
    tem kanji (nome proprio, leitura especial), a leitura fica no texto entre parenteses logo depois delas:
    "大丈夫(だいじょうぶ)だ！" (ajuda a traducao com nomes); senao sai do texto."""
    def caixa(ln):
        p = np.asarray(ln["caixa"], np.float32)
        return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())
    cx = [caixa(ln) for ln in linhas]
    original = list(cx)  # caixas antes de crescer com o furigana: e nelas que as letras ficam espacadas
    leituras: dict[int, list] = {}  # linha principal -> [(posicao no texto, onde comeca, leitura)]
    fora = set()
    for i, ln in enumerate(linhas):
        if not _KANA.match(ln["texto"].strip()):
            continue
        x1, y1, x2, y2 = cx[i]
        melhor, menor_vao = None, None
        for j, (a1, b1, a2, b2) in enumerate(cx):
            if j == i or j in fora:
                continue
            # furigana so existe sobre kanji: linha sem kanji (efeito sonoro "ズキンッ", outra coluna so de
            # kana como "できない") nunca e dona de furigana -- antes uma coluna de fala sumia assim, e a caixa
            # de um efeito sonoro gigante crescia (bloco branco)
            if not _KANJI.search(linhas[j]["texto"]):
                continue
            vertical = b2 - b1 > a2 - a1
            if vertical:  # furigana a direita da coluna, bem mais fino que ela (mas nao minusculo perto dela)
                grossura, minha = a2 - a1, x2 - x1
                vao = x1 - a2
                encostado = -0.2 * grossura <= vao <= 0.5 * grossura or (a1 + 0.5 * grossura <= x1 <= a2)
                junto = min(y2, b2) - max(y1, b1) > 0.5 * (y2 - y1)
            else:  # furigana em cima da linha horizontal
                grossura, minha = b2 - b1, y2 - y1
                vao = b1 - y2
                encostado = -0.2 * grossura <= vao <= 0.5 * grossura
                junto = min(x2, a2) - max(x1, a1) > 0.5 * (x2 - x1)
            fino = 0.25 * grossura <= minha < 0.65 * grossura
            if fino and encostado and junto and (menor_vao is None or abs(vao) < menor_vao):
                melhor, menor_vao = j, abs(vao)
        if melhor is None:
            continue
        a1, b1, a2, b2 = cx[melhor]
        u = (min(a1, x1), min(b1, y1), max(a2, x2), max(b2, y2))
        linhas[melhor]["caixa"] = [[u[0], u[1]], [u[2], u[1]], [u[2], u[3]], [u[0], u[3]]]
        cx[melhor] = u
        fora.add(i)
        # quais letras da linha principal o furigana cobre (coluna: pela altura; linha deitada: pela largura)
        texto = linhas[melhor]["texto"].strip()
        o1, p1, o2, p2 = original[melhor]
        coluna = p2 - p1 > o2 - o1
        trecho = _letras_cobertas(texto, y1, y2, p1, p2) if coluna else _letras_cobertas(texto, x1, x2, o1, o2)
        leitura = ln["texto"].strip().strip("・･")
        if trecho and leitura and _KANJI.search(texto[trecho[0]:trecho[1]]):
            # as letras nao tem todas o mesmo tamanho e o furigana nem sempre cobre a palavra inteira:
            # a leitura vai para o fim da sequencia de kanji ("大丈(だいじょう)夫" -> "大丈夫(だいじょう)");
            # pedacos de furigana que o OCR partiu caem no mesmo lugar e sao emendados
            fim = trecho[1]
            if not _KANJI.match(texto[fim - 1]):
                fim = max(k + 1 for k in range(trecho[0], trecho[1]) if _KANJI.match(texto[k]))
            while fim < len(texto) and _KANJI.match(texto[fim]):
                fim += 1
            leituras.setdefault(melhor, []).append((fim, y1 if coluna else x1, leitura))
    for j, lista in leituras.items():
        if j in fora:
            continue
        texto = linhas[j]["texto"].strip()
        junto: dict[int, str] = {}
        for pos, _, leitura in sorted(lista):  # dois furiganas no mesmo kanji (OCR partiu): emenda na ordem
            junto[pos] = junto.get(pos, "") + leitura
        for pos in sorted(junto, reverse=True):
            texto = texto[:pos] + f"({junto[pos]})" + texto[pos:]
        linhas[j]["texto"] = texto
    return [ln for i, ln in enumerate(linhas) if i not in fora]


def juntar_colunas(linhas: list[dict], blocos: list, juntar: str = "") -> list[dict]:
    """Texto vertical (japones/chines): o OCR devolve uma linha por coluna, e cada coluna virava uma fala
    separada no app (traducao em pedacos, cada um espremido na largura de uma coluna). Junta as colunas da
    mesma fala (mesmo balao, ou mesmo bloco do detector de letras) numa linha so, lidas da direita para a
    esquerda. Feito depois da limpeza, que continua apagando coluna por coluna."""
    def caixa(ln):
        p = np.asarray(ln["caixa"], np.float32)
        return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())

    def fala(i):
        x1, y1, x2, y2 = cx[i]
        if linhas[i].get("balao") is not None:
            return ("b", linhas[i]["balao"])
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        for k, (a1, b1, a2, b2, _) in enumerate(blocos):
            if a1 - 4 <= mx <= a2 + 4 and b1 - 4 <= my <= b2 + 4:
                return ("t", k)
        return None

    cx = [caixa(ln) for ln in linhas]
    grupos: dict = {}
    for i, ln in enumerate(linhas):
        x1, y1, x2, y2 = cx[i]
        if (y2 - y1) < 1.3 * (x2 - x1) or not _CJK.search(ln["texto"]):
            continue
        chave = fala(i)
        if chave is not None:
            grupos.setdefault(chave, []).append(i)
    fora, novas = set(), []
    for chave, membros in grupos.items():
        membros.sort(key=lambda i: -(cx[i][0] + cx[i][2]))  # direita para a esquerda
        # no mesmo balao e uma fala so (duas partes no mesmo balao se sobreporiam no app); fora de balao,
        # so colunas vizinhas de verdade: perto uma da outra e na mesma altura
        trechos = [[membros[0]]]
        for i in membros[1:]:
            if chave[0] == "b":
                trechos[-1].append(i)
                continue
            a = cx[trechos[-1][-1]]
            b = cx[i]
            larg = max(a[2] - a[0], b[2] - b[0])
            perto = a[0] - b[2] <= 1.5 * larg
            mesma_altura = min(a[3], b[3]) - max(a[1], b[1]) > 0.25 * min(a[3] - a[1], b[3] - b[1])
            if perto and mesma_altura:
                trechos[-1].append(i)
            else:
                trechos.append([i])
        for t in trechos:
            if len(t) < 2:
                continue
            u = (min(cx[i][0] for i in t), min(cx[i][1] for i in t), max(cx[i][2] for i in t), max(cx[i][3] for i in t))
            nova = dict(linhas[t[0]])
            nova["caixa"] = [[u[0], u[1]], [u[2], u[1]], [u[2], u[3]], [u[0], u[3]]]
            nova["texto"] = juntar.join(linhas[i]["texto"].strip() for i in t)
            nova["confianca"] = min(linhas[i]["confianca"] for i in t)
            novas.append((t[0], nova))
            fora.update(t)
    saida = [ln for i, ln in enumerate(linhas) if i not in fora]
    return saida + [n for _, n in sorted(novas, key=lambda p: p[0])]


def _reler_deitadas(motor: RapidOCR, img: np.ndarray, linhas: list[dict]) -> None:
    """Texto deitado de lado (faixa alta e fina): o OCR so gira para um lado, entao frase que se le de
    baixo para cima sai de cabeca para baixo (lixo). Nessas linhas, quando a leitura e fraca, le de novo
    girando para os dois lados e fica com a melhor."""
    H, W = img.shape[:2]
    for ln in linhas:
        pts = np.asarray(ln["caixa"], np.float32)
        x1, y1 = max(0, int(pts[:, 0].min()) - 2), max(0, int(pts[:, 1].min()) - 2)
        x2, y2 = min(W, int(np.ceil(pts[:, 0].max())) + 2), min(H, int(np.ceil(pts[:, 1].max())) + 2)
        if y2 - y1 < 2.0 * (x2 - x1) or x2 - x1 < 6 or ln["confianca"] >= 0.85:
            continue
        rec = img[y1:y2, x1:x2]
        melhor = (ln["confianca"], ln["texto"])
        for k in (1, -1):
            try:
                r = motor(np.ascontiguousarray(np.rot90(rec, k)), use_det=False, use_cls=False, use_rec=True)
                if r.txts and r.scores and float(r.scores[0]) > melhor[0] + 0.05:
                    melhor = (float(r.scores[0]), r.txts[0])
            except Exception:
                pass
        if melhor[1] != ln["texto"]:
            ln["texto"], ln["confianca"] = melhor[1], round(melhor[0], 4)


_detector_baloes = None
_paralelo = ThreadPoolExecutor(max_workers=FILAS)


def detector_baloes() -> DetectorBaloes:
    """Baloes na placa integrada Intel (em paralelo com o texto na NVIDIA); sem Intel, vao para a placa do OCR
    (NVIDIA/DirectML) ou, sem placa nenhuma, para o processador."""
    global _detector_baloes
    if _detector_baloes is None:
        modelo = str(AQUI / "modelos" / "bolhas_manga109.onnx")
        try:
            _detector_baloes = DetectorBaloes(modelo, 1024, "intel", cache_intel=str(AQUI / "cache_openvino"))
        except Exception as erro:  # sem placa Intel / sem OpenVINO
            print(f"  (placa Intel indisponivel: {erro}; baloes vao para: {provedores.nome()})", flush=True)
            _detector_baloes = DetectorBaloes(modelo, 1024, "nvidia", cache_intel=str(AQUI / "cache_openvino"))
    return _detector_baloes


def baloes_da_pagina(baloes, linhas: list[dict]) -> list[dict]:
    """Contorno de cada balao e, em cada linha, o indice do balao onde fica o centro dela (ou null)."""
    saida = []
    for b in baloes:
        cont = b.contorno.astype(np.int32).reshape(-1, 1, 2)
        simples = cv2.approxPolyDP(cont, 0.004 * cv2.arcLength(cont, True), True).reshape(-1, 2)
        saida.append({"caixa": list(b.caixa), "contorno": simples.tolist(), "confianca": round(b.confianca, 3)})
    for ln in linhas:
        cx = sum(p[0] for p in ln["caixa"]) / 4
        cy = sum(p[1] for p in ln["caixa"]) / 4
        ln["balao"] = next((i for i, b in enumerate(baloes)
                            if cv2.pointPolygonTest(b.contorno.astype(np.float32).reshape(-1, 1, 2), (cx, cy), False) >= 0),
                           None)
    return saida


_CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯豈-﫿]")


def eh_lixo(ln: dict, idioma: str) -> bool:
    """Leituras falsas: desenho/letra de fantasia lidos como texto ("88888", "AVvthtLxt18", "国")."""
    texto = ln["texto"]
    if idioma == "en" and _CJK.search(texto):
        return True  # pagina em ingles: ideograma/hangul lido e desenho ou onomatopeia original
    if ln["balao"] is not None:
        return False  # dentro de balao: confia no que leu
    if ln["confianca"] < 0.75:
        return True
    return not any(c.isalpha() for c in texto)  # so numeros/simbolos fora de balao


_SOSIAS = str.maketrans({"ー": "-", "一": "-", "－": "-", "―": "-", "丨": "I", "｜": "I", "口": "O", "〇": "O",
                         "！": "!", "？": "?", "，": ",", "．": ".", "：": ":", "；": ";", "（": "(", "）": ")",
                         "～": "~", "〜": "~", "「": '"', "」": '"', "『": '"', "』": '"', "。": ".", "、": ",",
                         "・": ".", "…": "...", "‥": ".."})


def trocar_sosias(linhas: list[dict]) -> int:
    """EXPERIMENTAL. Pagina em lingua latina: o leitor (treinado em japones) as vezes devolve o sosia
    japones de um sinal ("IーI" por "I-I", "WHAT？"). A linha era jogada fora como lixo (ideograma em pagina
    latina) e o texto original sobrava no balao. Troca so quando o resto da linha e latino."""
    n = 0
    for ln in linhas:
        t = ln["texto"]
        if not _CJK.search(t) and t.isascii():
            continue
        novo = t.translate(_SOSIAS)
        if novo != t and not _CJK.search(novo):
            ln["texto"] = novo
            n += 1
    return n


def resgatar_numeros(linhas: list[dict], lixo: list[bool]) -> None:
    """EXPERIMENTAL. Linha so de numeros/sinais fora de balao ("201...", "100%") era descartada, e o
    original sobrava ao lado da traducao ("Room" traduzido, "201..." intacto). Fica quando tem numero, a
    leitura e firme e esta colada (mesmo bloco) em uma linha boa."""
    from limpeza import _agrupar, caixa_linha
    caixas = [caixa_linha(ln) for ln in linhas]
    for g in _agrupar(caixas):
        if not any(not lixo[i] and linhas[i].get("balao") is None for i in g):
            continue
        for i in g:
            ln = linhas[i]
            if lixo[i] and ln["confianca"] >= 0.75 and any(c.isdigit() for c in ln["texto"])                     and not _CJK.search(ln["texto"]):
                lixo[i] = False


def baloes_e_letras(img: np.ndarray):
    """Na placa Intel, um depois do outro (enquanto a NVIDIA le o texto): baloes e mascara das letras."""
    brutos = detector_baloes().detectar(img)
    t = time.perf_counter()
    letra, blocos = texto_ctd.analisar(img, cache=str(AQUI / "cache_openvino"))
    return brutos, letra, blocos, int((time.perf_counter() - t) * 1000)


def _sobras_no_bloco(letra: np.ndarray, caixas: list, x1: int, y1: int, x2: int, y2: int) -> list:
    """Pedacos de letra (mascara do detector) dentro de um bloco que ja tem linhas lidas, mas que nenhuma
    linha cobre: uma palavra ou coluna que o OCR pulou ("A" de "A VIBRASLAP...", coluna "できない")."""
    m = letra[y1:y2, x1:x2] > 0.5
    if m.sum() < 20:
        return []
    coberto = np.zeros_like(m)
    tamanhos = []
    for c in caixas:
        a1, b1 = int(c[:, 0].min()) - x1 - 3, int(c[:, 1].min()) - y1 - 3
        a2, b2 = int(c[:, 0].max()) - x1 + 3, int(c[:, 1].max()) - y1 + 3
        if a2 <= 0 or b2 <= 0 or a1 >= m.shape[1] or b1 >= m.shape[0]:
            continue
        coberto[max(0, b1):max(0, b2), max(0, a1):max(0, a2)] = True
        tamanhos.append(min(a2 - a1, b2 - b1))
    if not tamanhos:
        return []
    letra_px = float(np.median(tamanhos))  # grossura de uma linha = tamanho de uma letra
    resto = (m & ~coberto).astype(np.uint8)
    k = max(3, int(letra_px * 0.5)) | 1
    resto = cv2.dilate(resto, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    n, _, st, _ = cv2.connectedComponentsWithStats(resto)
    saida = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        # pelo menos uma letra inteira (pontinho, resto de contorno e borda de balao nao)
        if w < 0.6 * letra_px or h < 0.6 * letra_px or area < 0.8 * letra_px * letra_px:
            continue
        saida.append((x1 + x, y1 + y, x1 + x + w, y1 + y + h))
    return saida


def reler_misturadas(motor: RapidOCR, img: np.ndarray, linhas: list[dict]) -> int:
    """Pagina em lingua latina: linha com letras latinas e um ideograma no meio ("Il do 王" = "I'll do it!" em
    letra de mao) era jogada fora inteira como lixo, e o balao ficava sem traducao. Le o recorte de novo em
    outras escalas; sem leitura limpa, tira so os ideogramas."""
    H, W = img.shape[:2]
    trocadas = 0
    for ln in linhas:
        texto = ln["texto"]
        if not _CJK.search(texto) or sum(c.isascii() and c.isalpha() for c in texto) < 3:
            continue
        p = np.asarray(ln["caixa"], np.float32)
        x1, y1 = int(p[:, 0].min()), int(p[:, 1].min())
        x2, y2 = int(p[:, 0].max()), int(p[:, 1].max())
        folga = max(8, int(0.6 * (y2 - y1)))
        a1, b1, a2, b2 = max(0, x1 - folga), max(0, y1 - folga), min(W, x2 + folga), min(H, y2 + folga)
        melhor = None
        for esc in (1.0, 1.5, 0.8):
            rec = cv2.resize(img[b1:b2, a1:a2], None, fx=esc, fy=esc, interpolation=cv2.INTER_CUBIC)
            rec = cv2.copyMakeBorder(rec, 16, 16, 16, 16, cv2.BORDER_REPLICATE)
            try:
                r = motor(rec, use_det=True, use_cls=False, use_rec=True)
            except Exception:
                continue
            if r.boxes is None:
                continue
            for t, conf in zip(r.txts, r.scores):
                if _CJK.search(t) or float(conf) < 0.6 or sum(c.isalpha() for c in t) < 2:
                    continue
                if melhor is None or (len(t.strip()), float(conf)) > (len(melhor[0].strip()), melhor[1]):
                    melhor = (t, float(conf))
        if melhor is not None:
            ln["texto"], ln["confianca"] = melhor[0], round(melhor[1], 4)
        else:
            ln["texto"] = " ".join(_CJK.sub("", texto).split())
        trocadas += 1
    return trocadas


def partir_linhas_de_dois_baloes(motor: RapidOCR, img: np.ndarray, linhas: list[dict], brutos: list) -> int:
    """EXP: dois baloes grudados lado a lado: o leitor as vezes devolve UMA linha atravessando os dois
    ("ALL CHASING   DAWNBARTH"). Onde o balao tem linhas lado a lado (limpeza._colunas), a linha que cruza o vao
    e cortada no maior espaco em branco perto dele e cada metade e lida de novo."""
    import limpeza
    if not limpeza.COLUNAS:
        return 0
    caixas = [limpeza.caixa_linha(ln) for ln in linhas]
    cinza = None
    novas, tirar = [], set()
    for b in brutos:
        x1, y1, x2, y2 = b.caixa
        dentro = []
        for i, (lx1, ly1, lx2, ly2) in enumerate(caixas):
            cx, cy = (lx1 + lx2) // 2 - x1, (ly1 + ly2) // 2 - y1
            if 0 <= cy < b.mascara.shape[0] and 0 <= cx < b.mascara.shape[1] and b.mascara[cy, cx]:
                dentro.append(i)
        if len(dentro) < 2:
            continue
        cx_ = [caixas[i] for i in dentro]
        col = limpeza._colunas(cx_)
        if not col:
            continue
        # o vao: entre o par lado a lado mais afastado (o mesmo que _colunas usou)
        par = [(max(A[0], B[0]) - min(A[2], B[2]), min(A[2], B[2]), max(A[0], B[0])) for k, A in enumerate(cx_) for B in cx_[k + 1:]
               if min(A[3], B[3]) - max(A[1], B[1]) > 0.5 * min(A[3] - A[1], B[3] - B[1])]
        vao, g1, g2 = max(par)
        meio = (g1 + g2) / 2
        for i in dentro:
            a, c, d, e = caixas[i]
            h = e - c
            if i in tirar or a > meio - 1.0 * h or d < meio + 1.0 * h or h > d - a:
                continue
            if cinza is None:
                cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            rec = cinza[c:e, a:d].astype(np.int16)
            tinta = (np.abs(rec - np.median(rec)) > 60).any(axis=0)
            # maior trecho sem tinta que encosta na faixa do vao
            # trechos sem tinta dentro da linha; o vao entre os baloes e o que fica na faixa do vao e e bem maior
            # que os espacos entre palavras da propria linha
            vaos, k = [], 0
            while k < len(tinta):
                if not tinta[k]:
                    f = k
                    while f < len(tinta) and not tinta[f]:
                        f += 1
                    if k > 0 and f < len(tinta) and f - k >= 0.15 * h:
                        vaos.append((k, f))
                    k = f
                else:
                    k += 1
            na_faixa = [v for v in vaos if a + v[0] < g2 + h and a + v[1] > g1 - h]
            melhor = max(na_faixa, key=lambda v: v[1] - v[0], default=None)
            if melhor is not None:
                outros = [v[1] - v[0] for v in vaos if v != melhor]
                if outros and melhor[1] - melhor[0] < 1.5 * max(outros):
                    melhor = None
            if melhor is None or melhor[0] < 0.5 * h or len(tinta) - melhor[1] < 0.5 * h:
                continue
            metades = []
            for xa, xb in ((a, a + melhor[0]), (a + melhor[1], d)):
                pad = max(4, h // 4)
                crop = img[max(0, c - 2):e + 2, max(0, xa - pad):xb + pad]
                try:
                    r = motor(crop, use_det=False, use_cls=False, use_rec=True)
                    t, conf = (r.txts[0], float(r.scores[0])) if r.txts else ("", 0.0)
                except Exception:
                    t, conf = "", 0.0
                if len(t.strip()) < 1 or conf < 0.5:
                    metades = None
                    break
                ln = dict(linhas[i])
                ln["caixa"] = [[xa, c], [xb, c], [xb, e], [xa, e]]
                ln["texto"], ln["confianca"] = t, round(conf, 4)
                metades.append(ln)
            if metades:
                tirar.add(i)
                novas.extend((i, m_) for m_ in metades)
    if tirar:
        por_linha = {}
        for i, ln in novas:
            por_linha.setdefault(i, []).append(ln)
        linhas[:] = [x for i, ln in enumerate(linhas) for x in (por_linha[i] if i in tirar else [ln])]
    return len(tirar)


def _baloes_vazios(brutos: list, linhas: list[dict]) -> list:
    """Baloes de fala sem nenhuma linha lida dentro ("I'll do it!" em letra de mao que o detector do OCR nao
    viu): entram como blocos a reler, na frente dos blocos do detector de manga (nota 2.0 > as notas dele)."""
    centros = [np.asarray(ln["caixa"], np.float32).mean(axis=0) for ln in linhas]
    vazios = []
    for b in brutos:
        if b.confianca < 0.6:
            continue
        x1, y1, x2, y2 = b.caixa
        if not any(x1 <= c[0] <= x2 and y1 <= c[1] <= y2 for c in centros):
            vazios.append((x1, y1, x2, y2, 2.0))
    return vazios


def ler_faltantes(motor: RapidOCR, img: np.ndarray, linhas: list[dict], blocos: list,
                  letra: np.ndarray | None = None) -> int:
    """Blocos de texto que o detector de manga viu mas onde o OCR nao achou nenhuma linha (fala com letra
    estilizada, texto pequeno, contorno grosso): le o recorte de novo, ampliado se for pequeno. Em bloco que
    ja tem linhas, le de novo so os pedacos de letra que nenhuma linha cobre."""
    H, W = img.shape[:2]
    caixas = [np.asarray(ln["caixa"], np.float32) for ln in linhas]
    novas = 0
    regioes = []
    for x1, y1, x2, y2, _ in sorted(blocos, key=lambda b: -b[4])[:12]:
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        coberto = False
        for c in caixas:
            cx, cy = float(c[:, 0].mean()), float(c[:, 1].mean())
            if x1 - 4 <= cx <= x2 + 4 and y1 - 4 <= cy <= y2 + 4:
                coberto = True
                break
        if not coberto:
            regioes.append((x1, y1, x2, y2, None))
        elif letra is not None:
            dentro = [c for c in caixas if x1 - 4 <= float(c[:, 0].mean()) <= x2 + 4 and y1 - 4 <= float(c[:, 1].mean()) <= y2 + 4]
            regioes += [(a, b, c, d, dentro) for a, b, c, d in _sobras_no_bloco(letra, dentro, x1, y1, x2, y2)]
    for x1, y1, x2, y2, ja_lidas in regioes[:16]:
        base = max(6, int(0.15 * min(x2 - x1, y2 - y1)))
        # 2a tentativa (so bloco inteiro sem linha): recorte mais folgado e menos ampliado. Letra de mao pequena
        # ("I'll do it!") ampliada 3x virava "Il do 王!" com nota baixa; com mais folga e 1,5x le direito.
        tentativas = [(base, 3.0)] + ([(max(3 * base, 24), 1.5)] if ja_lidas is None else [])
        melhor: list[dict] = []
        for folga, esc_max in tentativas:
            a1, b1 = max(0, x1 - folga), max(0, y1 - folga)
            a2, b2 = min(W, x2 + folga), min(H, y2 + folga)
            rec = img[b1:b2, a1:a2]
            esc = 1.0
            if min(rec.shape[:2]) < 120:  # texto pequeno: amplia para o detector do OCR enxergar
                esc = min(esc_max, 120.0 / max(1, min(rec.shape[:2])))
                rec = cv2.resize(rec, None, fx=esc, fy=esc, interpolation=cv2.INTER_CUBIC)
            # moldura branca: o detector do OCR erra linhas coladas na borda do recorte
            rec = cv2.copyMakeBorder(rec, 16, 16, 16, 16, cv2.BORDER_REPLICATE)
            try:
                r = motor(rec, use_det=True, use_cls=False, use_rec=True)
            except Exception:
                continue
            if r.boxes is None:
                continue
            achadas = []
            for caixa, texto, conf in zip(r.boxes, r.txts, r.scores):
                if float(conf) < 0.6 or not any(ch.isalnum() for ch in texto):
                    continue
                pts = [[round((float(x) - 16) / esc + a1, 1), round((float(y) - 16) / esc + b1, 1)] for x, y in caixa]
                p = np.asarray(pts, np.float32)
                cx, cy = float(p[:, 0].mean()), float(p[:, 1].mean())
                if ja_lidas is not None:
                    # recorte de uma sobra: so vale o que cai na sobra e nao repete uma linha ja lida
                    if not (x1 - 2 <= cx <= x2 + 2 and y1 - 2 <= cy <= y2 + 2):
                        continue
                    if any(c[:, 0].min() - 2 <= cx <= c[:, 0].max() + 2 and c[:, 1].min() - 2 <= cy <= c[:, 1].max() + 2
                           for c in ja_lidas):
                        continue
                elif any(c[:, 0].min() - 2 <= cx <= c[:, 0].max() + 2 and c[:, 1].min() - 2 <= cy <= c[:, 1].max() + 2
                         for c in caixas):
                    continue  # o recorte folgado pegou uma linha vizinha ja lida
                achadas.append({"caixa": pts, "texto": texto, "confianca": round(float(conf), 4)})
            # fica a leitura mais completa ("do" sozinho perde para "Il do t!")
            if sum(len(a["texto"].strip()) for a in achadas) > sum(len(a["texto"].strip()) for a in melhor):
                melhor = achadas
        linhas.extend(melhor)
        novas += len(melhor)
    return novas


def processar(dados: bytes, idioma: str, layout: "layout_rf.Layout | None" = None, rtl: bool | None = None) -> dict:
    """layout = do RF-DETR (layout_rf), se ja estiver pronto; rtl = quadros da direita para a esquerda
    (None: so no japones)."""
    img = cv2.imdecode(np.frombuffer(dados, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "imagem invalida")
    q = pool(idioma)
    motor = q.get()  # espera uma fila livre (no maximo FILAS paginas na placa ao mesmo tempo)
    try:
        t0 = time.perf_counter()
        futuro = _paralelo.submit(baloes_e_letras, img)  # baloes (Intel) enquanto le o texto (NVIDIA)
        linhas = ler(motor, img)
        t_texto = time.perf_counter()
        brutos, letra, blocos, ms_letras = futuro.result()
        extras = ler_faltantes(motor, img, linhas, list(blocos or []) + _baloes_vazios(brutos, linhas), letra)
        if idioma == "en":  # so onde eh_lixo descarta ideograma
            trocar_sosias(linhas)
            reler_misturadas(motor, img, linhas)
        partidas = partir_linhas_de_dois_baloes(motor, img, linhas, brutos)
        t_baloes = time.perf_counter()
    finally:
        q.put(motor)  # a placa ja pode ler a proxima pagina; o resto e so processador
    brutos = separar_baloes(img, brutos, linhas)
    n_detector = len(brutos)
    if SINTETICOS:
        import baloes_sinteticos  # so no servidor experimental
        brutos = brutos + baloes_sinteticos.achar(img, brutos, linhas, letra)
    baloes = baloes_da_pagina(brutos, linhas)
    for b in baloes[n_detector:]:
        b["sintetico"] = True
    if idioma == "ja":
        linhas = juntar_furigana(linhas)
    lixo = [eh_lixo(ln, idioma) for ln in linhas]
    if idioma == "en":
        resgatar_numeros(linhas, lixo)
    linhas = [ln for ln, fora in zip(linhas, lixo) if not fora]
    if layout is not None:
        layout_uso.marcar_sfx(linhas, layout)  # "tipo": "sfx"
    estilo_linhas(img, linhas, letra)  # cor, contorno e degrade da letra original (antes de apagar)
    cores, remendos = limpar(img, brutos, linhas, letra, frozenset(range(n_detector, len(brutos))))
    for b, bruto, cor in zip(baloes, brutos, cores):
        b.update(cor)
        b["tipo"] = tipo_balao(img, bruto, cor.get("fundo"))
    estilo_fonte.classificar(img, linhas, baloes)  # "fonte_estilo" (normal/grito/sfx/narracao/manuscrita)
    if idioma in ("ja", "multi", "ko"):
        linhas = juntar_colunas(linhas, blocos, " " if idioma == "ko" else "")
    relidas = segunda_leitura.revisar_ja(img, linhas) if idioma == "ja" else 0  # tira furigana grudado
    quadros = None
    if layout is not None:  # ordem de leitura pelos quadros
        quadros = layout_uso.ordenar(linhas, baloes, layout, idioma == "ja" if rtl is None else rtl)
    fim = time.perf_counter()
    ms = int((fim - t0) * 1000)
    etapas = {"texto": int((t_texto - t0) * 1000), "baloes_espera": int((t_baloes - t_texto) * 1000),
              "limpeza": int((fim - t_baloes) * 1000), "letras": ms_letras, "achadas_pelo_detector": extras,
              "furigana_tirado": relidas}
    res = {"largura": img.shape[1], "altura": img.shape[0], "idioma": idioma,
           "linhas": linhas, "baloes": baloes, "remendos": remendos, "ms": ms, "etapas": etapas}
    if quadros is not None:
        res["quadros"] = quadros
    return res


app = FastAPI(title="Servidor OCR Fork Nox")
contador = {"paginas": 0}


vistos = set()


def pelo_tunel(request: Request) -> bool:
    """Pedido que veio de fora de casa pelo tunel do Cloudflare (ele sempre poe estes cabecalhos)."""
    return "cf-connecting-ip" in request.headers or "cf-ray" in request.headers


def ip_de(request: Request) -> str:
    """IP de verdade do aparelho: pelo tunel, todo pedido chega de 127.0.0.1 (o cloudflared)."""
    return request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "?")


def avisar_aparelho(request: Request):
    ip = ip_de(request)
    if ip not in vistos:
        vistos.add(ip)
        print(f"  aparelho conectado: {ip}" + ("  (de fora de casa)" if pelo_tunel(request) else ""), flush=True)


def _igual(a: str, b: str) -> bool:
    return secrets.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def conferir_senha(request: Request, authorization: str, aceita_chave: bool, aceita_senha: bool) -> None:
    """Senha errada conta para o bloqueio (8 erros = 15 min parado), por aparelho."""
    ip = ip_de(request)
    agora = time.time()
    recentes = [t for t in _erros.get(ip, []) if agora - t < BLOQUEIO_S]
    if len(recentes) >= ERROS_MAX:
        raise HTTPException(429, "muitas senhas erradas; tente de novo em 15 minutos")
    dada = authorization.removeprefix("Bearer ").strip()
    ok = (aceita_chave and _igual(dada, CHAVE)) or (aceita_senha and _igual(dada, SENHA))
    if not ok:
        _erros[ip] = recentes + [agora]
        motivo = ("a senha de 6 numeros so vale em casa; pareie o celular no Wi-Fi de casa"
                  if pelo_tunel(request) and _igual(dada, SENHA) else "confira a 'Senha do servidor' no app")
        print(f"  RECUSADO: senha errada vinda de {ip} ({motivo})"
              + ("  -> bloqueado por 15 min" if len(recentes) + 1 >= ERROS_MAX else ""), flush=True)
        raise HTTPException(401, "senha errada")
    _erros.pop(ip, None)


@app.get("/saude")
def saude(request: Request):
    avisar_aparelho(request)
    lay = layout_rf.resumo()
    return {"ok": True, "modelo": f"PP-OCRv6 Small ({provedores.nome()}) + baloes Manga109", "placa": provedores.modo(),
            "baloes_em": detector_baloes().dispositivo,
            "filas": FILAS, "paginas_lidas": contador["paginas"], "remoto": bool(_tunel and _tunel.ativo),
            "layout": lay["estado"], "layout_fila": lay["fila"], "layout_em": lay["dispositivo"], "layout_ms": lay["ms_medio"]}


@app.post("/parear")
def parear(request: Request, authorization: str = Header("")):
    """Uma vez, em casa: o app manda a senha de 6 numeros e recebe a chave longa + o canal onde o PC publica
    o endereco de fora de casa. Pelo tunel e sempre recusado (a senha curta so vale na rede de casa)."""
    avisar_aparelho(request)
    if pelo_tunel(request):
        raise HTTPException(403, "pareamento so no Wi-Fi de casa")
    conferir_senha(request, authorization, aceita_chave=False, aceita_senha=True)
    print(f"  celular pareado: {ip_de(request)} (ja pode usar de fora de casa)", flush=True)
    return {"chave": CHAVE, "canal": CANAL, "enderecos": [u for u, _ in enderecos()]}


def _idioma_e_leitura(request: Request, authorization: str, lang: str, leitura: str) -> tuple[str, bool | None]:
    avisar_aparelho(request)
    # chave longa: de qualquer lugar; senha de 6 numeros: so em casa (pelo tunel daria para chutar)
    conferir_senha(request, authorization, aceita_chave=True, aceita_senha=not pelo_tunel(request))
    idioma = IDIOMAS.get(lang.lower())
    if idioma is None:
        raise HTTPException(400, f"idioma nao suportado: {lang} (use en, zh, ja ou ko)")
    return idioma, {"rtl": True, "ltr": False}.get(leitura.lower())


@app.post("/ocr")
async def ocr(request: Request, lang: str = Query("en"), leitura: str = Query(""), authorization: str = Header("")):
    idioma, rtl = _idioma_e_leitura(request, authorization, lang, leitura)
    dados = await request.body()
    if not dados or len(dados) > MAX_BYTES:
        raise HTTPException(400, "envie os bytes da imagem no corpo (max 30 MB)")
    # layout (RF-DETR): se ja estiver pronto (pagina pedida antes) entra agora; senao vai para a fila
    rid = layout_rf.hash_de(dados)
    lay = layout_rf.pegar(rid)
    pendente = lay is None and layout_rf.pedir(rid, dados)
    with layout_rf.primeiro_plano():
        res = await asyncio.to_thread(processar, dados, idioma, lay, rtl)
    res["layout"] = "pronto" if lay is not None else "pendente" if pendente else "off"
    if pendente:
        res["refino_id"] = rid
    contador["paginas"] += 1
    print(f"  pagina {contador['paginas']}: {len(res['linhas'])} linhas, {len(res['baloes'])} baloes em {res['ms']} ms "
          f"({res['largura']}x{res['altura']}, {idioma}, layout {res['layout']}) {res['etapas']}", flush=True)
    return res


@app.get("/refino/{refino_id}")
async def refino(refino_id: str, request: Request, lang: str = Query("en"), leitura: str = Query(""),
                 authorization: str = Header("")):
    """A mesma pagina refeita com o layout: {"estado": "pendente"} enquanto ele nao fica pronto; depois, o
    mesmo JSON do /ocr com "layout": "pronto". 404 = a pagina ja saiu da memoria (desistir)."""
    idioma, rtl = _idioma_e_leitura(request, authorization, lang, leitura)
    estado = layout_rf.situacao(refino_id)
    if estado == "pendente":
        return {"estado": "pendente"}
    lay, dados = layout_rf.pegar(refino_id), layout_rf.dados_de(refino_id)
    if estado != "pronto" or lay is None or dados is None:
        raise HTTPException(404, "pagina nao esta mais na memoria do servidor")
    with layout_rf.primeiro_plano():
        res = await asyncio.to_thread(processar, dados, idioma, lay, rtl)
    res["layout"], res["refino_id"] = "pronto", refino_id
    print(f"  refino: {len(res['linhas'])} linhas, {len(res.get('quadros', []))} quadros em {res['ms']} ms "
          f"(layout {lay.ms} ms)", flush=True)
    return res


def ip_da_rede() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return "?"


def enderecos() -> list[tuple[str, str]]:
    """Enderecos deste PC que o celular pode usar: (url, onde funciona). Tailscale (100.64-127.x) funciona de
    qualquer lugar; os outros so no mesmo Wi-Fi."""
    ips = set()
    try:
        ips.update(i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET))
    except OSError:
        pass
    ips.add(ip_da_rede())
    saida = []
    for ip in sorted(ips):
        p = [int(x) for x in ip.split(".")] if ip.count(".") == 3 else [0]
        if p[0] == 100 and 64 <= p[1] <= 127:
            saida.insert(0, (f"http://{ip}:{PORTA}", "de qualquer lugar (Tailscale)"))
        elif p[0] == 192 and p[1] == 168 or p[0] == 10 or (p[0] == 172 and 16 <= p[1] <= 31):
            saida.append((f"http://{ip}:{PORTA}", "mesmo Wi-Fi"))
    return saida


def responder_busca():
    """O botao "Procurar servidor" do app grita na rede (UDP, mesma porta); aqui o PC responde com os
    enderecos dele. Nao manda a senha: ela continua sendo digitada no celular."""
    import json
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind(("0.0.0.0", PORTA))
    except OSError as e:
        print(f"  (busca automatica desligada: {e})", flush=True)
        return
    while True:
        try:
            dados, quem = s.recvfrom(256)
            if dados.startswith(b"NOX-OCR?"):
                lista = [u for u, _ in enderecos()]
                s.sendto(json.dumps({"nox_ocr": 1, "nome": socket.gethostname(), "enderecos": lista}).encode(), quem)
        except OSError:
            time.sleep(1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"Carregando o modelo na placa de video ({provedores.nome()})...", flush=True)
    t0 = time.perf_counter()
    layout_rf.iniciar()  # layout (RF-DETR) carrega em segundo plano; sem o modelo, fica desligado
    if not layout_rf.disponivel():
        print("  (layout da pagina desligado: " + ("OCR_LAYOUT=0" if not layout_rf.LIGADO else
              "falta modelos/" + layout_rf.MODELO.name + "; veja exportar_layout.py") + ")")
    q = pool("en")
    m = q.get(); m(np.full((64, 256, 3), 255, np.uint8)); q.put(m)  # aquecimento
    detector_baloes().detectar(np.full((1000, 700, 3), 255, np.uint8))
    texto_ctd.mascara(np.full((1000, 700, 3), 255, np.uint8), cache=str(AQUI / "cache_openvino"))
    import lama
    lama.disponivel()
    print(f"Pronto em {time.perf_counter() - t0:.0f}s.\n")
    print(f"  Senha: {SENHA}      (no app: Configuracoes > Traducao > OCR > Senha do servidor)")
    if HOST == "0.0.0.0":
        import threading
        threading.Thread(target=responder_busca, daemon=True).start()
        print("  No app, toque em \"Procurar servidor\" (celular no mesmo Wi-Fi) ou digite um endereco:")
        for url, onde in enderecos():
            print(f"     {url:<28} {onde}")
    if HOST == "127.0.0.1" or os.environ.get("OCR_SEM_INTERNET") == "1":
        print("  Acesso de fora de casa: desligado" + (" (OCR_SO_PC=1)" if HOST == "127.0.0.1" else " (OCR_SEM_INTERNET=1)"))
    else:
        print("  Acesso de fora de casa: ligando... (pareie o celular uma vez em casa)")
        _tunel = remoto.Tunel(PORTA, CHAVE, CANAL, avisar=lambda m: print(m, flush=True)).iniciar()
    print(f"  Emulador: http://10.0.2.2:{PORTA}")
    print("\nPara desligar, feche esta janela.\n", flush=True)
    uvicorn.run(app, host=HOST, port=PORTA, log_level="warning")
