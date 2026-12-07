r"""Estilo da letra de cada linha, para o app escolher a fonte da traducao: "fonte_estilo" =
  "normal"     fala comum;
  "grito"      fala com "!" em letra bem maior ou bem mais grossa que as falas normais da pagina;
  "sfx"        onomatopeia fora de balao, conservador: uma palavra curta isolada e grande/inclinada/com
               contorno, letra repetida ("AAAAH") ou katakana curto; ou "tipo": "sfx" do modelo de layout.
               Serve so para escolher a fonte (o app decide o que e efeito pelo "tipo" do layout);
  "narracao"   dentro de caixa retangular (balao tipo "caixa": narracao, janela de sistema);
  "manuscrita" traco de grossura irregular (pincel/caneta) ou letra minuscula numa pagina de maiusculas.
So medidas baratas (grossura do traco pela distancia ate o fundo, tamanho, inclinacao); roda no processador
depois da limpeza ter os tipos dos baloes. Nunca falha a pagina: linha sem medida fica "normal".
"""
from __future__ import annotations

import math
import re

import cv2
import numpy as np

_CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯豈-﫿]")
_KATAKANA = re.compile(r"^[ァ-ヺー・ッッ！？!?…〜~]+$")


def _caixa(ln):
    p = np.asarray(ln["caixa"], np.float32)
    return p, float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())


def _medir(img: np.ndarray, ln: dict) -> dict | None:
    """Altura da letra, grossura media do traco e quanto ela varia ao longo do traco (letra de forma ~0,2;
    pincel/caneta bem mais), e a inclinacao da linha em graus."""
    H, W = img.shape[:2]
    p, x1, y1, x2, y2 = _caixa(ln)
    a1, b1, a2, b2 = max(0, int(x1)), max(0, int(y1)), min(W, int(math.ceil(x2))), min(H, int(math.ceil(y2)))
    if a2 - a1 < 6 or b2 - b1 < 6:
        return None
    rec = img[b1:b2, a1:a2]
    borda = np.concatenate([rec[0], rec[-1], rec[:, 0], rec[:, -1]])
    fundo = np.median(borda, axis=0)
    dif = np.abs(rec.astype(np.int16) - fundo).max(axis=2)
    tracos = (dif > 60).astype(np.uint8)
    if tracos.sum() < 20:
        return None
    dist = cv2.distanceTransform(tracos, cv2.DIST_L2, 3)
    # centro do traco = maximos locais da distancia (esqueleto aproximado)
    centro = (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8))) & (dist >= 1.0)
    d = dist[centro]
    if len(d) < 10:
        return None
    grossura = 2.0 * float(np.median(d))
    variacao = float(np.std(d) / max(1e-6, np.mean(d)))
    vertical = (y2 - y1) > 1.3 * (x2 - x1)
    altura = (x2 - x1) if vertical else (y2 - y1)
    # inclinacao: lado de cima da caixa (pontos em ordem: sup-esq, sup-dir, inf-dir, inf-esq)
    dx, dy = float(p[1, 0] - p[0, 0]), float(p[1, 1] - p[0, 1])
    angulo = math.degrees(math.atan2(dy, dx)) if not vertical else 0.0
    return {"altura": float(altura), "grossura": grossura, "variacao": variacao, "angulo": angulo,
            "vertical": vertical}


def classificar(img: np.ndarray, linhas: list[dict], baloes: list[dict]) -> None:
    """Grava "fonte_estilo" em cada linha. baloes = a lista da resposta (com "tipo"). Nunca derruba a pagina."""
    try:
        _classificar(img, linhas, baloes)
    except Exception as e:
        print(f"Estilo da fonte falhou nesta pagina: {e}", flush=True)
        for ln in linhas:
            ln.setdefault("fonte_estilo", "normal")


def _classificar(img: np.ndarray, linhas: list[dict], baloes: list[dict]) -> None:
    medidas = []
    for ln in linhas:
        try:
            medidas.append(_medir(img, ln))
        except Exception:
            medidas.append(None)
    # referencia da pagina: falas dentro de balao (se nao houver, todas as linhas medidas)
    ref = [m for m, ln in zip(medidas, linhas) if m and ln.get("balao") is not None] or [m for m in medidas if m]
    alt_ref = float(np.median([m["altura"] for m in ref])) if ref else 0.0
    gro_ref = float(np.median([m["grossura"] / max(1.0, m["altura"]) for m in ref])) if ref else 0.0
    letras_pag = "".join(ln["texto"] for ln in linhas)
    lat = [c for c in letras_pag if c.isalpha() and c.isascii()]
    pagina_maiuscula = len(lat) >= 20 and sum(c.isupper() for c in lat) >= 0.8 * len(lat)
    caixas = [_caixa(ln)[1:] for ln in linhas]
    for k, (ln, m) in enumerate(zip(linhas, medidas)):
        ln["fonte_estilo"] = _decidir(ln, m, baloes, alt_ref, gro_ref, pagina_maiuscula, _sozinha(k, caixas, linhas))


def _sozinha(k: int, caixas: list, linhas: list) -> bool:
    """Linha fora de balao sem outra linha de texto colada (em cima/embaixo ou ao lado, na mesma altura de letra):
    fala grande escrita a mao fora de balao ("THAT'S WHEN / I STRIKE!") vem em varias linhas juntas."""
    x1, y1, x2, y2 = caixas[k]
    h, w = y2 - y1, x2 - x1
    g = min(h, w)
    for j, (a1, b1, a2, b2) in enumerate(caixas):
        if j == k or linhas[j].get("balao") is not None:
            continue
        gj = min(b2 - b1, a2 - a1)
        if not (0.5 * g <= gj <= 2.0 * g):
            continue
        vao_v = max(b1 - y2, y1 - b2)
        vao_h = max(a1 - x2, x1 - a2)
        if vao_v <= 1.2 * g and vao_h <= 1.2 * g:
            return False
    return True


def _decidir(ln, m, baloes, alt_ref, gro_ref, pagina_maiuscula, sozinha=True) -> str:
    texto = ln["texto"].strip()
    letras = [c for c in texto if c.isalpha()]
    i = ln.get("balao")
    tipo = baloes[i].get("tipo") if i is not None and i < len(baloes) else None
    if ln.get("tipo") == "sfx":  # o modelo de layout ja marcou como onomatopeia
        return "sfx"
    if tipo == "caixa":
        return "narracao"
    if m is None or alt_ref <= 0:
        return "normal"
    grande = m["altura"] / alt_ref
    grosso = (m["grossura"] / max(1.0, m["altura"])) / max(1e-6, gro_ref)
    cjk = bool(_CJK.search(texto))
    if i is None and sozinha:
        # "sfx" so por aqui e bem conservador (fala grande desenhada fora de balao virava efeito e o app nao
        # traduzia): uma palavra so, sem apostrofo, curta, isolada, e grande/inclinada/enfeitada; ou letra
        # repetida ("AAAAH", "DODDD"); no japones, so katakana curto ("ドスッ", "ビリ")
        palavra = texto.strip("!?！？.…~ー-")
        inclinado = abs(m["angulo"]) >= 8
        enfeitado = "contorno" in ln or "cor_topo" in ln
        if cjk:
            if _KATAKANA.match(texto) and len(palavra) <= 4 and (grande >= 1.3 or inclinado or enfeitado):
                return "sfx"
        elif palavra.isalpha() and len(palavra) <= 8:
            repetida = bool(re.search(r"([A-Za-z])", palavra))
            if repetida or grande >= 1.8 or inclinado or enfeitado:
                return "sfx"
    # "manuscrita" so pela pista mais segura: frase em minusculas numa pagina toda em maiusculas, dentro de
    # balao (a medida de traco irregular errava em desenho e logotipo e em "BOOF")
    lat = [c for c in letras if c.isascii()]
    if i is not None and pagina_maiuscula and len(texto.split()) >= 2 and len(lat) >= 6             and sum(c.islower() for c in lat) >= 0.6 * len(lat):
        return "manuscrita"
    if ("!" in texto or "！" in texto) and (grande >= 1.4 or grosso >= 1.5):
        return "grito"
    return "normal"
