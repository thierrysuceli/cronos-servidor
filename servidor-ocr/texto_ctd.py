"""Mascara das letras (comic-text-detector, treinado em manga): diz pixel a pixel onde ha letra.

A limpeza usa isto para apagar so a letra (com contorno e brilho) e nao o desenho em volta. Roda na placa
integrada Intel (OpenVINO), junto com o detector de baloes, para nao gastar a memoria da NVIDIA.
Sem Intel/modelo, devolve None e a limpeza segue com o metodo antigo (diferenca de cor).
"""
from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

MODELO = Path(__file__).parent / "modelos" / "comic_text_detector.onnx"
LADO = 1024
BLOCO_MIN = 0.45  # confianca minima de um bloco de texto

_pedido = None
_falhou = False
_trava = threading.Lock()


def _carregar(cache: str):
    global _pedido, _falhou
    if _pedido is not None or _falhou:
        return _pedido
    with _trava:
        if _pedido is not None or _falhou:
            return _pedido
        try:
            import openvino as ov
            import provedores
            if not MODELO.exists():
                raise FileNotFoundError(MODELO)
            core = ov.Core()
            intel = provedores.placa_intel(core)
            if intel is None and provedores.modo() != "cpu":  # sem Intel: na placa do OCR (NVIDIA/DirectML)
                _pedido = _PedidoOrt(provedores)
                print(f"Detector de letras pronto ({provedores.nome()})", flush=True)
            else:  # placa Intel; sem placa nenhuma, OpenVINO no processador
                _pedido = core.compile_model(str(MODELO), intel or "CPU",
                                             {"PERFORMANCE_HINT": "LATENCY", "CACHE_DIR": cache}).create_infer_request()
                print(f"Detector de letras pronto ({'placa Intel' if intel else 'processador'})", flush=True)
        except Exception as e:  # sem modelo / sem OpenVINO: melhor ficar sem
            _falhou = True
            print(f"Detector de letras desligado: {e}", flush=True)
    return _pedido


class _PedidoOrt:
    """O mesmo jeito de chamar do OpenVINO (infer / get_output_tensor), mas no onnxruntime."""

    class _Saida:
        def __init__(self, data):
            self.data = data

    def __init__(self, provedores):
        import onnxruntime as ort
        self.s = ort.InferenceSession(str(MODELO), provedores.opcoes_ort(), providers=provedores.provedores_ort())
        self.nome = self.s.get_inputs()[0].name
        self.saidas = []

    def infer(self, entrada: dict):
        self.saidas = self.s.run(None, {self.nome: next(iter(entrada.values()))})

    def get_output_tensor(self, i: int):
        return self._Saida(self.saidas[i])


def _rodar(pedido, img: np.ndarray) -> tuple[np.ndarray, list]:
    h, w = img.shape[:2]
    esc = LADO / max(h, w)
    nh, nw = max(1, round(h * esc)), max(1, round(w * esc))
    tela = np.zeros((LADO, LADO, 3), np.uint8)
    tela[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    x = tela[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    pedido.infer({0: x})
    seg = pedido.get_output_tensor(1).data[0, 0, :nh, :nw]
    # blocos de texto (um por fala): [cx, cy, l, a, objeto, classe1, classe2] na entrada de 1024
    blk = pedido.get_output_tensor(0).data[0]
    conf = blk[:, 4] * blk[:, 5:].max(axis=1)
    sel = conf > BLOCO_MIN
    blocos = []
    if sel.any():
        b, c = blk[sel], conf[sel]
        caixas = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 2], b[:, 3]], 1)
        for k in np.array(cv2.dnn.NMSBoxes(caixas.tolist(), c.tolist(), BLOCO_MIN, 0.35)).flatten():
            x1, y1, bw, bh = caixas[k] / esc
            blocos.append((max(0, int(x1)), max(0, int(y1)), min(w, int(x1 + bw + 1)), min(h, int(y1 + bh + 1)),
                           float(c[k])))
    return cv2.resize(seg, (w, h), interpolation=cv2.INTER_LINEAR), blocos


def mascara(img: np.ndarray, cache: str = "cache_openvino") -> np.ndarray | None:
    return analisar(img, cache)[0]


def analisar(img: np.ndarray, cache: str = "cache_openvino") -> tuple[np.ndarray | None, list]:
    """(probabilidade de letra 0..1 do tamanho da pagina, blocos de texto [(x1, y1, x2, y2, confianca)]),
    ou (None, []) se o detector nao estiver disponivel. Tiras altas de webtoon vao em pedacos quase
    quadrados com sobreposicao (na mascara fica o maior valor; blocos repetidos sao unidos)."""
    pedido = _carregar(cache)
    if pedido is None:
        return None, []
    h, w = img.shape[:2]
    alt = int(w * 1.4)
    try:
        with _trava:
            if h <= alt * 1.15:
                return _rodar(pedido, img)
            saida = np.zeros((h, w), np.float32)
            todos = []
            passo = int(alt * 0.8)
            n = int(np.ceil((h - alt) / passo)) + 1
            for i in range(n):
                topo = round(i * (h - alt) / (n - 1))
                m, blocos = _rodar(pedido, img[topo:topo + alt])
                np.maximum(saida[topo:topo + alt], m, out=saida[topo:topo + alt])
                todos += [(x1, y1 + topo, x2, y2 + topo, c) for x1, y1, x2, y2, c in blocos]
            finais = []
            for b in sorted(todos, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])):
                if not any(_dentro(b, f) > 0.6 for f in finais):
                    finais.append(b)
            return saida, finais
    except Exception as e:
        print(f"Detector de letras falhou nesta pagina: {e}", flush=True)
        return None, []


def _dentro(a, b) -> float:
    """Parte da caixa a que esta dentro da caixa b."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1, (a[2] - a[0]) * (a[3] - a[1]))
