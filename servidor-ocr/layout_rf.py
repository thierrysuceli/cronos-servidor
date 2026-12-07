r"""
Layout da pagina em segundo plano (RF-DETR "koharu-layout-highres", Apache-2.0): quadros, texto,
onomatopeias e baloes, cada um com mascara. Leva ~1,5-2,5 s por pagina na placa Intel (tira de webtoon vai
em pedacos: 3-8 s; sem Intel, no processador, ~20 s), entao nao segura o /ocr:
a pagina sai na hora sem ele ("layout": "pendente" + "refino_id") e o app pede /refino/<id> depois; quando o
layout fica pronto a pagina e refeita com ele (a pagina "se corrige sozinha"). Como o app pede paginas
adiantado, a fila costuma andar na frente do leitor.

Fila: uma pagina por vez, na ordem de chegada; pedido com mais de 2 min na fila e pulado (o leitor ja passou
dela; se o app ainda perguntar por ela em /refino, volta para a fila). Resultados ficam na memoria
(ultimas 200 paginas), pela soma sha1 dos bytes da imagem.

Modelo: modelos/koharu_layout_960.onnx (OCR_LAYOUT_RES=1152 usa o de 1152: mais lento, quase igual).
Nao ha ONNX pronto para baixar: ele sai uma vez de exportar_layout.py (veja la). Sem o arquivo, ou com
OCR_LAYOUT=0, tudo segue como antes ("layout": "off").
"""
from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
RES = int(os.environ.get("OCR_LAYOUT_RES", "960"))
MODELO = AQUI / "modelos" / f"koharu_layout_{RES}.onnx"
LIGADO = os.environ.get("OCR_LAYOUT", "1") != "0"
CLASSES = ("texto", "sfx", "balao", "quadro")
LIMIAR = np.array([0.25, 0.4, 0.4, 0.4, np.inf], np.float32)  # o do koharu (a 5a saida e "nada")
MAX_SELECAO = 160
MEDIA = np.array([0.485, 0.456, 0.406], np.float32)
DESVIO = np.array([0.229, 0.224, 0.225], np.float32)
MAX_PRONTOS = 200    # layouts guardados
MAX_DADOS = 64       # imagens guardadas para refazer a pagina em /refino
VALIDADE_S = 120     # pedido mais velho que isso na fila e pulado


class Item:
    """Uma deteccao. caixa = (x1, y1, x2, y2) da mascara na pagina; mascara = recorte booleano da caixa
    (guardada compactada: 1 bit por pixel)."""
    __slots__ = ("classe", "caixa", "conf", "_bits", "_forma")

    def __init__(self, classe: str, caixa, conf: float, mascara: np.ndarray | None):
        self.classe, self.caixa, self.conf = classe, tuple(int(v) for v in caixa), float(conf)
        self._forma = None if mascara is None else mascara.shape
        self._bits = None if mascara is None else np.packbits(mascara, axis=None)

    @property
    def mascara(self) -> np.ndarray | None:
        if self._bits is None:
            return None
        n = self._forma[0] * self._forma[1]
        return np.unpackbits(self._bits, count=n).reshape(self._forma).astype(bool)

    def __repr__(self):
        return f"Item({self.classe}, {self.caixa}, {self.conf:.2f})"


@dataclass
class Layout:
    largura: int
    altura: int
    itens: list
    ms: int

    def de(self, classe: str) -> list:
        return [i for i in self.itens if i.classe == classe]


# ---------------------------------------------------------------- modelo

class _Modelo:
    def __init__(self):
        import openvino as ov
        import provedores
        core = ov.Core()
        cache = str(AQUI / "cache_openvino")
        intel = provedores.placa_intel(core)
        self.pedido, self.dispositivo = None, "processador"
        if intel:
            try:
                # prioridade baixa na placa: baloes e letras da pagina que acabou de chegar passam na frente
                cfg = {"PERFORMANCE_HINT": "LATENCY", "CACHE_DIR": cache,
                       "GPU_QUEUE_PRIORITY": "LOW", "GPU_QUEUE_THROTTLE": "LOW"}
                self.pedido = core.compile_model(str(MODELO), intel, cfg).create_infer_request()
                self.dispositivo = "intel"
            except Exception as e:
                print(f"  (layout: placa Intel falhou: {e}; vai no processador)", flush=True)
        if self.pedido is None:
            # no processador: metade dos nucleos (o resto continua livre para a limpeza das paginas)
            cfg = {"PERFORMANCE_HINT": "LATENCY", "CACHE_DIR": cache,
                   "INFERENCE_NUM_THREADS": max(2, (os.cpu_count() or 4) // 2)}
            self.pedido = core.compile_model(str(MODELO), "CPU", cfg).create_infer_request()

    def rodar(self, x: np.ndarray):
        self.pedido.infer({0: x})
        return [self.pedido.get_output_tensor(i).data.copy() for i in range(3)]


def _detectar(modelo: _Modelo, img: np.ndarray) -> list[Item]:
    """Uma imagem (pagina ou pedaco): lado maior -> RES, completa de branco embaixo/a direita."""
    h, w = img.shape[:2]
    s = RES / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    tela = np.full((RES, RES, 3), 255, np.uint8)
    tela[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    x = (tela[:, :, ::-1].astype(np.float32) / 255.0 - MEDIA) / DESVIO
    caixas, logits, mascaras = modelo.rodar(np.ascontiguousarray(x.transpose(2, 0, 1)[None]))
    nc = logits.shape[-1]
    p = 1.0 / (1.0 + np.exp(-logits[0].astype(np.float32).reshape(-1)))
    top = np.argsort(-p)[:MAX_SELECAO]
    conf, q, cls = p[top], top // nc, top % nc
    ok = conf > LIMIAR[cls]
    conf, q, cls = conf[ok], q[ok], cls[ok]
    escolha: dict[int, int] = {}  # um rotulo por consulta: texto ganha; senao o de maior nota
    for i, (qq, cc) in enumerate(zip(q, cls)):
        if qq not in escolha or cc == 0:
            escolha[qq] = i
    lado_m = mascaras.shape[-1]
    f = lado_m / RES                    # pixels da mascara por pixel da entrada
    mh, mw = int(np.ceil(nh * f)), int(np.ceil(nw * f))  # parte da mascara que cobre a pagina
    por_m = 1.0 / (f * s)               # pixels da pagina por pixel da mascara
    itens = []
    for i in sorted(escolha.values()):
        m = mascaras[0, q[i], :mh, :mw]
        lig = m > 0
        if not lig.any():
            continue
        ys, xs = np.nonzero(lig)
        a1, b1, a2, b2 = max(0, xs.min() - 1), max(0, ys.min() - 1), min(mw, xs.max() + 2), min(mh, ys.max() + 2)
        classe = CLASSES[cls[i]]
        # recorte da mascara ampliado direto para o tamanho real (so a area do objeto)
        px1, py1 = int(a1 * por_m), int(b1 * por_m)
        px2, py2 = min(w, int(np.ceil(a2 * por_m))), min(h, int(np.ceil(b2 * por_m)))
        if px2 - px1 < 4 or py2 - py1 < 4:
            continue
        grande = cv2.resize(m[b1:b2, a1:a2].astype(np.float32), (px2 - px1, py2 - py1),
                            interpolation=cv2.INTER_LINEAR) > 0
        yy, xx = np.nonzero(grande)
        if len(yy) < 16:
            continue
        c1, d1, c2, d2 = xx.min(), yy.min(), xx.max() + 1, yy.max() + 1
        caixa = (px1 + c1, py1 + d1, px1 + c2, py1 + d2)
        itens.append(Item(classe, caixa, conf[i], None if classe == "quadro" else grande[d1:d2, c1:c2]))
    return _suprimir(itens)


def _iou(a, b) -> float:
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / max(u, 1e-6)


def _dentro(a, b) -> float:
    """Parte da caixa a que esta dentro da caixa b."""
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return i / max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)


def _suprimir(itens: list[Item]) -> list[Item]:
    """Repetidos da mesma classe (IoU >= 0.5); texto quase todo dentro de outro texto mais confiavel sai."""
    ficam: list[Item] = []
    for d in sorted(itens, key=lambda d: -d.conf):
        if not any(k.classe == d.classe and (_iou(d.caixa, k.caixa) >= 0.5 or
                                             (d.classe == "texto" and _dentro(d.caixa, k.caixa) >= 0.8))
                   for k in ficam):
            ficam.append(d)
    return ficam


def analisar(modelo: _Modelo, img: np.ndarray) -> list[Item]:
    """Pagina inteira; tira alta de webtoon vai em pedacos quase quadrados com sobreposicao."""
    h, w = img.shape[:2]
    if h <= 1.6 * w:  # pagina de manga (1:1,5) vai inteira
        return _detectar(modelo, img)
    alt = int(w * 1.4)
    passo = int(alt * 0.75)
    n = int(np.ceil((h - alt) / passo)) + 1
    todos = []  # (item, cortado pela borda de dentro do pedaco)
    for k in range(n):
        topo = round(k * (h - alt) / (n - 1))
        for it in _detectar(modelo, img[topo:topo + alt]):
            x1, y1, x2, y2 = it.caixa
            corta = (y1 <= 3 and topo > 0) or (y2 >= alt - 3 and topo + alt < h)
            it.caixa = (x1, y1 + topo, x2, y2 + topo)
            todos.append((it, corta))
    # quadro maior que um pedaco: as partes cortadas do mesmo quadro viram uma so
    quadros = [[it, c] for it, c in todos if it.classe == "quadro"]
    juntou = True
    while juntou:
        juntou = False
        for i in range(len(quadros)):
            for j in range(i + 1, len(quadros)):
                a, b = quadros[i][0].caixa, quadros[j][0].caixa
                larg = min(a[2] - a[0], b[2] - b[0])
                mesma_coluna = min(a[2], b[2]) - max(a[0], b[0]) > 0.85 * larg
                encostam = min(a[3], b[3]) - max(a[1], b[1]) > -8
                if mesma_coluna and encostam and (quadros[i][1] or quadros[j][1]) and _iou(a, b) < 0.9:
                    quadros[i][0].caixa = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                    quadros[i][1] = quadros[i][1] and quadros[j][1]
                    del quadros[j]
                    juntou = True
                    break
            if juntou:
                break
    resto = [(it, c) for it, c in todos if it.classe != "quadro"] + [tuple(q) for q in quadros]
    # repetidos entre pedacos: fica o inteiro (nao cortado) e maior
    resto.sort(key=lambda t: (t[1], -(t[0].caixa[2] - t[0].caixa[0]) * (t[0].caixa[3] - t[0].caixa[1])))
    finais: list[Item] = []
    for it, _ in resto:
        if any(f.classe == it.classe and _dentro(it.caixa, f.caixa) > 0.6 for f in finais):
            continue
        finais.append(it)
    return finais


# ---------------------------------------------------------------- fila em segundo plano

_cond = threading.Condition()
_fila: deque = deque()          # (hash, quando entrou)
_na_fila: set = set()
_prontos: OrderedDict = OrderedDict()   # hash -> Layout
_dados: OrderedDict = OrderedDict()     # hash -> bytes da imagem
_atual: str | None = None
_estado = "desligado"           # desligado / carregando / pronto / falhou
_dispositivo = "-"
_thread: threading.Thread | None = None
_tempos: deque = deque(maxlen=20)
_ocupado = 0                    # paginas sendo lidas agora (/ocr e /refino)
ESPERA_MAX_S = 20               # com paginas chegando sem parar, o layout anda mesmo assim


class primeiro_plano:
    """with layout_rf.primeiro_plano(): ... -- enquanto uma pagina e lida, a fila do layout nao comeca outra
    (rodando junto, o detector de letras da pagina ficava ~250 ms mais lento na placa Intel)."""

    def __enter__(self):
        global _ocupado
        with _cond:
            _ocupado += 1

    def __exit__(self, *_):
        global _ocupado
        with _cond:
            _ocupado -= 1
            _cond.notify_all()


def disponivel() -> bool:
    return LIGADO and _estado != "falhou" and MODELO.exists()


def hash_de(dados: bytes) -> str:
    return hashlib.sha1(dados).hexdigest()


def iniciar() -> None:
    """Liga a fila (carrega o modelo em segundo plano). Pode chamar varias vezes."""
    global _thread, _estado
    with _cond:
        if _thread is not None or not disponivel():
            return
        _estado = "carregando"
        _thread = threading.Thread(target=_trabalhar, name="layout_rf", daemon=True)
        _thread.start()


def _trabalhar() -> None:
    global _estado, _dispositivo, _atual
    t = time.perf_counter()
    try:
        modelo = _Modelo()
        modelo.rodar(np.zeros((1, 3, RES, RES), np.float32))  # aquecimento
    except Exception as e:
        with _cond:
            _estado = "falhou"
            _fila.clear()
            _na_fila.clear()
            _cond.notify_all()
        print(f"Layout (RF-DETR) desligado: {e}", flush=True)
        return
    with _cond:
        _estado, _dispositivo = "pronto", modelo.dispositivo
    print(f"Layout (RF-DETR {RES}) pronto na {'placa Intel' if modelo.dispositivo == 'intel' else 'processador'}"
          f" em {time.perf_counter() - t:.0f}s", flush=True)
    while True:
        with _cond:
            while not _fila:
                _cond.wait()
            # pagina sendo lida agora tem a vez (a placa Intel e o processador sao divididos): espera ela sair.
            # No processador (~20 s por pagina, metade dos nucleos) so anda quando nao ha pagina sendo lida
            limite = time.time() + (ESPERA_MAX_S if modelo.dispositivo == "intel" else 1e9)
            while _ocupado and time.time() < limite:
                _cond.wait(timeout=max(0.01, limite - time.time()))
            h, quando = _fila.popleft()
            _na_fila.discard(h)
            dados = _dados.get(h)
            if dados is None or h in _prontos or time.time() - quando > VALIDADE_S:
                continue
            _atual = h
        lay = None
        try:
            t = time.perf_counter()
            img = cv2.imdecode(np.frombuffer(dados, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                itens = analisar(modelo, img)
                ms = int((time.perf_counter() - t) * 1000)
                lay = Layout(img.shape[1], img.shape[0], itens, ms)
                _tempos.append(ms)
        except Exception as e:
            print(f"  layout falhou nesta pagina: {e}", flush=True)
        with _cond:
            _atual = None
            if lay is not None:
                _prontos[h] = lay
                while len(_prontos) > MAX_PRONTOS:
                    _prontos.popitem(last=False)
            _cond.notify_all()


def pedir(h: str, dados: bytes) -> bool:
    """Guarda a imagem e poe na fila (se ainda nao tem layout). False = layout desligado."""
    if not disponivel():
        return False
    iniciar()
    with _cond:
        _dados[h] = dados
        _dados.move_to_end(h)
        while len(_dados) > MAX_DADOS:
            _dados.popitem(last=False)
        if h not in _prontos and h not in _na_fila and h != _atual:
            _fila.append((h, time.time()))
            _na_fila.add(h)
            _cond.notify_all()
    return True


def pegar(h: str) -> Layout | None:
    with _cond:
        lay = _prontos.get(h)
        if lay is not None:
            _prontos.move_to_end(h)
        return lay


def dados_de(h: str) -> bytes | None:
    with _cond:
        return _dados.get(h)


def situacao(h: str) -> str:
    """"pronto", "pendente" ou "esquecido" (imagem ja saiu da memoria, ou layout desligado)."""
    with _cond:
        if h in _prontos and h in _dados:
            return "pronto"
        if h in _na_fila or h == _atual:
            return "pendente"
        dados = _dados.get(h)
    if dados is not None and pedir(h, dados):  # tinha sido pulado (velho na fila): o app ainda quer
        return "pendente"
    return "esquecido"


def esperar(h: str, segundos: float) -> Layout | None:
    """Espera ate [segundos] o layout ficar pronto (testes)."""
    fim = time.time() + segundos
    with _cond:
        while h not in _prontos and _estado != "falhou" and time.time() < fim:
            _cond.wait(timeout=max(0.01, fim - time.time()))
        return _prontos.get(h)


def resumo() -> dict:
    with _cond:
        return {"estado": _estado if disponivel() or _estado == "falhou" else "off", "fila": len(_fila) + (_atual is not None),
                "dispositivo": _dispositivo, "res": RES,
                "ms_medio": int(np.mean(_tempos)) if _tempos else None}
