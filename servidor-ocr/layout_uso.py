r"""
O que o layout do RF-DETR (layout_rf.py) muda na pagina:
  - quadros -> ordem de leitura: "quadros" na resposta (ja na ordem), "quadro" e "ordem" em cada linha
  - linha fora de balao dentro de uma onomatopeia -> "tipo": "sfx"
Medido em ~100 paginas (manga en/ja, webtoon) e deixado de fora por nao ajudar: reler texto que so o RF via
(1 regiao em 54 paginas, e era lixo), dividir balao do YOLO em dois pelo RF (0 vezes em 265 paginas) e usar a
mascara de onomatopeia do RF na limpeza (a mascara as vezes pega o desenho junto: apagou uma espada).
"""
from __future__ import annotations

import numpy as np


def _caixa(ln: dict) -> tuple[float, float, float, float]:
    p = np.asarray(ln["caixa"], np.float32)
    return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())


def _no(ponto, c, folga: float = 0) -> bool:
    return c[0] - folga <= ponto[0] <= c[2] + folga and c[1] - folga <= ponto[1] <= c[3] + folga


def _dentro(a, b) -> float:
    """Parte da caixa a que esta dentro da caixa b."""
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return i / max(1, (a[2] - a[0]) * (a[3] - a[1]))


# ---------------------------------------------------------------- onomatopeias

def _parte_na_mascara(it, c) -> float:
    """Parte da caixa c (x1, y1, x2, y2) coberta pela mascara do item."""
    x1, y1, x2, y2 = (int(round(v)) for v in c)
    a1, b1 = max(x1, it.caixa[0]), max(y1, it.caixa[1])
    a2, b2 = min(x2, it.caixa[2]), min(y2, it.caixa[3])
    if a2 <= a1 or b2 <= b1:
        return 0.0
    m = it.mascara[b1 - it.caixa[1]:b2 - it.caixa[1], a1 - it.caixa[0]:a2 - it.caixa[0]]
    return float(m.sum()) / max(1, (x2 - x1) * (y2 - y1))


def marcar_sfx(linhas: list[dict], lay) -> int:
    """Linha fora de balao com o centro numa onomatopeia do RF e um pouco dela (5%) em cima da mascara (a
    mascara so cobre o traco das letras: 9 a 34% da caixa nas onomatopeias de verdade; as 23 linhas assim em
    ~100 paginas eram todas onomatopeias)."""
    sfx = lay.de("sfx")
    n = 0
    for ln in linhas:
        if ln.get("balao") is not None or not sfx:
            continue
        c = _caixa(ln)
        centro = ((c[0] + c[2]) / 2, (c[1] + c[3]) / 2)
        if any(_no(centro, it.caixa) and _parte_na_mascara(it, c) >= 0.05 for it in sfx):
            ln["tipo"] = "sfx"
            n += 1
    return n


# ---------------------------------------------------------------- ordem de leitura

def _faixas(caixas: dict, idx: list, eixo: int) -> list[list]:
    """Separa em faixas ao longo do eixo (1 = de cima para baixo, 0 = colunas) onde nenhuma caixa atravessa
    o vao (com tolerancia: quadros vizinhos encostam ou passam um pouco um do outro)."""
    ordem = sorted(idx, key=lambda i: caixas[i][eixo])
    faixas = [[ordem[0]]]
    fim = caixas[ordem[0]][eixo + 2]
    for i in ordem[1:]:
        ini, f = caixas[i][eixo], caixas[i][eixo + 2]
        ant = caixas[faixas[-1][-1]]
        tol = 0.12 * min(f - ini, ant[eixo + 2] - ant[eixo])
        if ini < fim - tol:
            faixas[-1].append(i)
            fim = max(fim, f)
        else:
            faixas.append([i])
            fim = f
    return faixas


def _xy(caixas: dict, idx: list, rtl: bool, nivel: int = 0) -> list:
    """Ordem de leitura por cortes: primeiro em faixas de cima para baixo; numa faixa sem corte horizontal,
    em colunas (da direita para a esquerda se rtl). Sem corte nenhum: pelo centro (altura, depois lado)."""
    if len(idx) <= 1 or nivel > 12:
        return list(idx)
    linhas = _faixas(caixas, idx, 1)
    if len(linhas) > 1:
        return [i for f in linhas for i in _xy(caixas, f, rtl, nivel + 1)]
    colunas = _faixas(caixas, idx, 0)
    if len(colunas) > 1:
        if rtl:
            colunas.reverse()
        return [i for f in colunas for i in _xy(caixas, f, rtl, nivel + 1)]
    sinal = -1 if rtl else 1
    return sorted(idx, key=lambda i: ((caixas[i][1] + caixas[i][3]) / 2, sinal * (caixas[i][0] + caixas[i][2]) / 2))


def ordenar(linhas: list[dict], baloes: list[dict], lay, rtl: bool) -> list:
    """Grava "quadro" e "ordem" em cada linha e devolve os quadros na ordem de leitura [[x1, y1, x2, y2]].
    rtl = quadros e baloes da direita para a esquerda (manga japones, inclusive traduzido)."""
    H, W = lay.altura, lay.largura
    qs = sorted((it.caixa for it in lay.de("quadro")), key=lambda c: -(c[2] - c[0]) * (c[3] - c[1]))
    quadros = []
    for c in qs:  # quadro quase todo dentro de outro (quadro dentro de quadro) nao conta
        if all(_dentro(c, o) < 0.85 for o in quadros):
            quadros.append(c)
    # unidades: cada balao com texto (as linhas dele ficam juntas) e cada linha fora de balao
    unidades: dict = {}
    for j, ln in enumerate(linhas):
        b = ln.get("balao")
        chave = ("b", b) if b is not None and b < len(baloes) else ("l", j)
        unidades.setdefault(chave, []).append(j)
    caixa_u = {}  # caixa do texto (nao do balao: balao dentro de balao, balao que passa do quadro)
    for chave, membros in unidades.items():
        cs = [_caixa(linhas[j]) for j in membros]
        caixa_u[chave] = (min(c[0] for c in cs), min(c[1] for c in cs), max(c[2] for c in cs), max(c[3] for c in cs))
    folga = 0.01 * max(H, W)

    def quadro_de(c):
        centro = ((c[0] + c[2]) / 2, (c[1] + c[3]) / 2)
        dentro = [k for k, q in enumerate(quadros) if _no(centro, q, folga)]
        return min(dentro, key=lambda k: (quadros[k][2] - quadros[k][0]) * (quadros[k][3] - quadros[k][1])) if dentro else None

    no_quadro: dict = {}
    soltas = []
    for chave, c in caixa_u.items():
        k = quadro_de(c)
        if k is None:
            soltas.append(chave)
        else:
            no_quadro.setdefault(k, []).append(chave)
    # topo: quadros e unidades soltas (texto entre quadros do webtoon) juntos
    topo = {("q", k): tuple(float(v) for v in q) for k, q in enumerate(quadros)}
    topo.update({("u", ch): caixa_u[ch] for ch in soltas})
    ordem_topo = _xy(topo, list(topo), rtl) if topo else []
    nova_pos: dict = {}
    ordem_u = []
    for item in ordem_topo:
        if item[0] == "q":
            k = item[1]
            nova_pos[k] = len(nova_pos)
            dentro = no_quadro.get(k, [])
            if dentro:
                ordem_u += _xy({ch: caixa_u[ch] for ch in dentro}, dentro, rtl)
        else:
            ordem_u.append(item[1])
    n = 0
    for chave in ordem_u:
        membros = unidades[chave]
        if len(membros) > 1:  # varias linhas no mesmo balao: colunas da direita para a esquerda (vertical)
            cx = {j: _caixa(linhas[j]) for j in membros}  # ou de cima para baixo, cada linha da esquerda p/ dir.
            vertical = all(c[3] - c[1] > 1.3 * (c[2] - c[0]) for c in cx.values())
            membros = _xy(cx, membros, vertical)
        k = quadro_de(caixa_u[chave])
        for j in membros:
            linhas[j]["ordem"] = n
            if k is not None:
                linhas[j]["quadro"] = nova_pos[k]
            n += 1
    return [[int(v) for v in quadros[k]] for k in sorted(nova_pos, key=nova_pos.get)]
