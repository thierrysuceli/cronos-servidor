r"""
Detector de baloes de fala (modelo YOLO de segmentacao em ONNX): devolve o contorno exato de cada balao.
Tiras altas de webtoon sao lidas em pedacos com sobreposicao; baloes repetidos entre pedacos sao unidos.
"""
import threading
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort


@dataclass
class Balao:
    caixa: tuple[int, int, int, int]   # x1, y1, x2, y2 na pagina
    contorno: np.ndarray               # pontos (N, 2) na pagina
    confianca: float
    mascara: np.ndarray                # recorte booleano do tamanho da caixa


class SessaoIntel:
    """Roda o modelo na placa Intel (OpenVINO). Entrada de tamanho fixo: e onde ela vai bem.
    processador=True: OpenVINO no processador (PC sem placa de video nenhuma; mais rapido que o onnxruntime)."""

    def __init__(self, caminho: str, cache: str, processador: bool = False):
        import openvino as ov
        import provedores
        core = ov.Core()
        intel = "CPU" if processador else provedores.placa_intel(core)
        if intel is None:
            raise RuntimeError("sem placa Intel")
        self.pedido = core.compile_model(caminho, intel, {"PERFORMANCE_HINT": "LATENCY", "CACHE_DIR": cache}
                                         ).create_infer_request()
        self.trava = threading.Lock()  # um pedido por vez na Intel

    def run(self, _, entrada: dict):
        with self.trava:
            self.pedido.infer({0: next(iter(entrada.values()))})
            return [self.pedido.get_output_tensor(i).data.copy() for i in (0, 1)]


class DetectorBaloes:
    def __init__(self, caminho: str, lado: int, dispositivo: str = "nvidia", confianca_min: float = 0.35,
                 cache_intel: str = "cache_openvino"):
        """dispositivo: "intel" (placa Intel), "nvidia" (a placa de video do OCR: CUDA ou DirectML; sem
        nenhuma, OpenVINO no processador) ou "cpu"."""
        import provedores
        if dispositivo == "nvidia" and provedores.modo() == "cpu":
            dispositivo = "cpu"
        self.dispositivo = dispositivo
        if dispositivo == "intel":
            self.sessao = SessaoIntel(caminho, cache_intel)
        elif dispositivo == "cpu":
            try:
                self.sessao = SessaoIntel(caminho, cache_intel, processador=True)
            except Exception:
                self.sessao = ort.InferenceSession(caminho, providers=["CPUExecutionProvider"])
        else:
            self.dispositivo = "dml" if provedores.modo() == "dml" else "nvidia"
            self.sessao = ort.InferenceSession(caminho, provedores.opcoes_ort(), providers=provedores.provedores_ort())
        self.entrada = "images"
        self.lado = lado
        self.conf_min = confianca_min

    def _rodar(self, img: np.ndarray) -> list[Balao]:
        h, w = img.shape[:2]
        esc = self.lado / max(h, w)
        nh, nw = round(h * esc), round(w * esc)
        tela = np.full((self.lado, self.lado, 3), 114, np.uint8)
        tela[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        x = tela[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        saida, prot = self.sessao.run(None, {self.entrada: x})
        saida = saida[0].T                              # (N, 4 + 1 + 32)
        conf = saida[:, 4]
        sel = conf >= self.conf_min
        saida, conf = saida[sel], conf[sel]
        if not len(saida):
            return []
        cx, cy, bw, bh = saida[:, 0], saida[:, 1], saida[:, 2], saida[:, 3]
        caixas = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], 1)
        manter = cv2.dnn.NMSBoxes(caixas.tolist(), conf.tolist(), self.conf_min, 0.5)
        manter = np.array(manter).flatten()
        _, nm, mh, mw = prot.shape
        coef = saida[manter, 5:5 + nm]
        logits = (coef @ prot[0].reshape(nm, -1)).reshape(-1, mh, mw)
        r = mh / self.lado  # escala entrada -> mascara de baixa resolucao
        res = []
        for i, k in enumerate(manter):
            bx1, by1, bw_, bh_ = caixas[k]
            x1, y1 = max(0, int(bx1 / esc)), max(0, int(by1 / esc))
            x2, y2 = min(w, int(np.ceil((bx1 + bw_) / esc))), min(h, int(np.ceil((by1 + bh_) / esc)))
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            # so a area do balao: recorta na mascara pequena e amplia direto para o tamanho real da caixa
            mx1, my1 = int(x1 * esc * r), int(y1 * esc * r)
            mx2, my2 = max(mx1 + 1, int(np.ceil(x2 * esc * r))), max(my1 + 1, int(np.ceil(y2 * esc * r)))
            m = cv2.resize(logits[i, my1:my2, mx1:mx2], (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR) > 0
            if m.sum() < 64:
                continue
            res.append(Balao((x1, y1, x2, y2), np.empty((0, 2)), float(conf[k]), m))
        return res

    def detectar(self, img: np.ndarray, altura_pedaco_rel: float = 2.0, sobreposicao_rel: float = 0.3) -> list[Balao]:
        h, w = img.shape[:2]
        alt = int(w * altura_pedaco_rel)
        if h <= alt * 1.15:
            pedacos = [0]
            alt = h
        else:
            passo = int(alt * (1 - sobreposicao_rel))
            n = int(np.ceil((h - alt) / passo)) + 1           # pedacos distribuidos por igual
            pedacos = [round(i * (h - alt) / (n - 1)) for i in range(n)]
        todos = []
        for topo in pedacos:
            for b in self._rodar(img[topo:topo + alt]):
                x1, y1, x2, y2 = b.caixa
                corta = (y1 <= 2 and topo > 0) or (y2 >= alt - 2 and topo + alt < h)  # encostado na borda do pedaco
                todos.append((Balao((x1, y1 + topo, x2, y2 + topo), b.contorno, b.confianca, b.mascara), corta))
        # une repetidos: fica o maior e que nao foi cortado pela borda do pedaco
        todos.sort(key=lambda t: (t[1], -(t[0].caixa[2] - t[0].caixa[0]) * (t[0].caixa[3] - t[0].caixa[1])))
        finais: list[Balao] = []
        for b, _ in todos:
            if any(_sobreposicao_menor(b.caixa, f.caixa) > 0.6 for f in finais):
                continue
            finais.append(b)
        for b in finais:
            cont, _ = cv2.findContours(b.mascara.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            maior = max(cont, key=cv2.contourArea).reshape(-1, 2)
            b.contorno = maior + np.array([b.caixa[0], b.caixa[1]])
        return sorted(finais, key=lambda b: (b.caixa[1], b.caixa[0]))


def _sobreposicao_menor(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    menor = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / max(1, menor)
