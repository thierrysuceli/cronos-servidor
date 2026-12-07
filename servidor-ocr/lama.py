"""Reconstrucao de fundo com textura (LaMa, ONNX) onde o texto original estava.

So e usado para texto em cima de textura (retícula, brilho, desenho). Fundo liso continua com a pintura
rapida de limpeza.py. Se o modelo nao existir ou a placa nao der conta, limpeza.py volta ao metodo antigo.
"""
from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

# preferido: LaMa treinado em manga/anime (retícula, hachura, linhas); sem ele, o generico (fotos)
_PASTA = Path(__file__).parent / "modelos"
MODELO = next((p for p in (_PASTA / "lama_manga.onnx", _PASTA / "lama_fp32.onnx") if p.exists()),
              _PASTA / "lama_fp32.onnx")
LADO = 512  # o modelo trabalha em 512x512

_sessao = None
_falhou = False
_trava = threading.Lock()


def disponivel() -> bool:
    return _carregar() is not None


def _carregar():
    global _sessao, _falhou
    if _sessao is not None or _falhou:
        return _sessao
    with _trava:
        if _sessao is not None or _falhou:
            return _sessao
        try:
            import onnxruntime as ort
            import provedores
            if not MODELO.exists():
                raise FileNotFoundError(MODELO)
            # NVIDIA: teto de memoria (a placa tem 4 GB e o OCR vem primeiro); se o LaMa nao couber, aquele
            # trecho volta para o metodo antigo (preencher devolve None) e o OCR segue normal.
            # Sem NVIDIA: qualquer placa pelo DirectML
            s = ort.InferenceSession(str(MODELO), provedores.opcoes_ort(),
                                     providers=provedores.provedores_ort(limite_mb=1_200))
            if s.get_providers()[0] == "CPUExecutionProvider":
                raise RuntimeError("LaMa sem placa de video (no processador seria lento demais)")
            if provedores.modo() == "dml":  # nem toda placa roda o LaMa pelo DirectML (Intel: MatMul falha)
                try:
                    s.run(None, {"image": np.zeros((1, 3, LADO, LADO), np.float32),
                                 "mask": np.zeros((1, 1, LADO, LADO), np.float32)})
                except Exception:
                    raise RuntimeError("esta placa nao roda o LaMa pelo DirectML") from None
            _sessao = s
            print(f"LaMa pronto (placa de video, {MODELO.stem})", flush=True)
        except Exception as e:  # sem modelo / sem memoria: fica o metodo antigo
            _falhou = True
            print(f"LaMa desligado: {e}", flush=True)
    return _sessao


def preencher(img: np.ndarray, mascara: np.ndarray, janela: tuple[int, int, int, int]) -> np.ndarray | None:
    """Reconstroi os pixels de [mascara] (pagina inteira, 0/1) dentro de [janela] (x1, y1, x2, y2).
    Devolve o recorte da janela ja reconstruido, ou None se o LaMa nao estiver disponivel."""
    s = _carregar()
    if s is None:
        return None
    x1, y1, x2, y2 = janela
    rec = img[y1:y2, x1:x2]
    m = mascara[y1:y2, x1:x2]
    h, w = rec.shape[:2]
    lado = max(h, w)
    # quadrado (o modelo e 512x512): completa espelhando a borda, para nao distorcer a imagem
    rec_q = cv2.copyMakeBorder(rec, 0, lado - h, 0, lado - w, cv2.BORDER_REFLECT)
    m_q = cv2.copyMakeBorder(m, 0, lado - h, 0, lado - w, cv2.BORDER_CONSTANT, value=0)
    a = cv2.resize(rec_q, (LADO, LADO), interpolation=cv2.INTER_AREA if lado > LADO else cv2.INTER_CUBIC)
    b = cv2.resize(m_q, (LADO, LADO), interpolation=cv2.INTER_NEAREST)
    b = cv2.dilate(b, np.ones((3, 3), np.uint8))  # reducao pode afinar a mascara: garante a letra toda
    x = cv2.cvtColor(a, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    y = (b[None, None] > 0).astype(np.float32)
    try:
        with _trava:  # uma pagina por vez na placa (memoria curta)
            out = s.run(None, {"image": x, "mask": y})[0][0]
    except Exception as e:
        print(f"LaMa falhou neste trecho: {e}", flush=True)
        return None
    out = out.transpose(1, 2, 0)
    if out.max() <= 1.5:  # o de manga devolve 0..1; o generico, 0..255
        out = out * 255.0
    out = np.clip(out, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    out = cv2.resize(out, (lado, lado), interpolation=cv2.INTER_CUBIC)[:h, :w]
    final = rec.copy()
    final[m > 0] = out[m > 0]
    return final
