r"""
Depois de ler o texto e achar os baloes:
  1. separa baloes grudados que o modelo devolveu como um so (dois blocos de texto + "pescoco" entre eles);
  2. mede a cor do fundo e do texto de cada balao (o app nao precisa mais analisar a imagem no celular);
  3. apaga o texto original e devolve so os pedacos limpos da pagina ("remendos").
     Dentro do balao a limpeza nunca encosta na borda; fora de balao apaga so os tracos das letras,
     entao o desenho e as cores (webtoon colorido, degrade) continuam como estavam.
"""
import base64
import os

import cv2
import numpy as np

from baloes import Balao


def caixa_linha(ln: dict) -> tuple[int, int, int, int]:
    pts = np.asarray(ln["caixa"], np.float32)
    return (int(pts[:, 0].min()), int(pts[:, 1].min()), int(np.ceil(pts[:, 0].max())), int(np.ceil(pts[:, 1].max())))


def _agrupar(caixas: list) -> list[list[int]]:
    """Junta linhas do mesmo bloco de texto (uma embaixo da outra). So serve para propor cortes: o balao
    so e cortado se o desenho confirmar (linha de borda entre os blocos ou "pescoco")."""
    pai = list(range(len(caixas)))

    def raiz(i):
        while pai[i] != i:
            pai[i] = pai[pai[i]]
            i = pai[i]
        return i

    for a in range(len(caixas)):
        for b in range(a + 1, len(caixas)):
            A, B = caixas[a], caixas[b]
            h = min(A[3] - A[1], B[3] - B[1])
            w = min(A[2] - A[0], B[2] - B[0])
            vao_vertical = max(B[1] - A[3], A[1] - B[3])         # negativo = mesma altura
            sobra_horizontal = min(A[2], B[2]) - max(A[0], B[0])  # negativo = vao entre elas
            if vao_vertical <= 0.8 * h and sobra_horizontal >= 0.2 * w:
                pai[raiz(a)] = raiz(b)
            # texto vertical (japones): colunas lado a lado, na mesma altura, sao a mesma fala
            elif A[3] - A[1] >= 1.3 * (A[2] - A[0]) and B[3] - B[1] >= 1.3 * (B[2] - B[0]) \
                    and -sobra_horizontal <= 0.8 * max(A[2] - A[0], B[2] - B[0]) and -vao_vertical >= 0.2 * h:
                pai[raiz(a)] = raiz(b)
    grupos: dict[int, list[int]] = {}
    for i in range(len(caixas)):
        grupos.setdefault(raiz(i), []).append(i)
    return list(grupos.values())


COLUNAS = os.environ.get("EXP_COLUNAS", "1") != "0"


def _colunas(caixas: list) -> list[list[int]] | None:
    """EXP: duas linhas deitadas NA MESMA ALTURA, lado a lado com vao entre elas, dentro do mesmo balao = duas falas
    (dois baloes grudados que o modelo devolveu como um). Um paragrafo nunca tem duas linhas na mesma altura.
    Devolve as linhas repartidas em esquerda/direita, ou None."""
    par = None
    for a in range(len(caixas)):
        for b in range(a + 1, len(caixas)):
            A, B = caixas[a], caixas[b]
            if A[3] - A[1] > A[2] - A[0] or B[3] - B[1] > B[2] - B[0]:
                continue  # coluna vertical (japones)
            h = min(A[3] - A[1], B[3] - B[1])
            sobe = min(A[3], B[3]) - max(A[1], B[1])
            vao = max(A[0], B[0]) - min(A[2], B[2])
            if sobe > 0.5 * h and vao > 0.3 * h and (par is None or vao > par[0]):
                par = (vao, a, b) if A[0] < B[0] else (vao, b, a)
    if par is None:
        return None
    _, e, d = par
    corte = (caixas[e][2] + caixas[d][0]) / 2
    esq = [i for i, c in enumerate(caixas) if (c[0] + c[2]) / 2 < corte]
    dir_ = [i for i, c in enumerate(caixas) if (c[0] + c[2]) / 2 >= corte]
    return [esq, dir_] if esq and dir_ else None


def _contorno(mascara: np.ndarray, x1: int, y1: int) -> np.ndarray:
    cont, _ = cv2.findContours(mascara.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(cont, key=cv2.contourArea).reshape(-1, 2) + np.array([x1, y1])


def _repartir(b: Balao, nucleo: np.ndarray, centros: list) -> list[Balao] | None:
    """nucleo = areas que nao se misturam. Se cada bloco de texto cai numa area diferente, cada pixel do balao
    vai para a area de bloco mais perto e o balao vira um por bloco."""
    x1, y1, _, _ = b.caixa
    m = b.mascara.astype(np.uint8)
    n, rotulos = cv2.connectedComponents(nucleo)
    if n < 3:
        return None
    dono = [int(rotulos[cy, cx]) for cx, cy in centros]
    if 0 in dono or len(set(dono)) < len(dono):
        return None  # dois blocos na mesma area: nada no desenho separa os dois
    # so as areas com texto puxam pixels; o resto do balao (cauda, borda) fica com a area de texto mais perta
    sementes = np.isin(rotulos, dono).astype(np.uint8)
    _, perto = cv2.distanceTransformWithLabels(1 - sementes, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP)
    tabela = np.zeros(int(perto.max()) + 1, np.int32)
    for c in dono:
        ys, xs = np.nonzero(rotulos == c)
        tabela[int(perto[ys[0], xs[0]])] = c
    mapa = tabela[perto]
    partes = []
    for c in dono:
        sub = (mapa == c) & (m > 0)
        ys, xs = np.nonzero(sub)
        if len(ys) < 64:
            return None
        bx1, by1, bx2, by2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        corte = sub[by1:by2, bx1:bx2]
        px1, py1 = int(x1 + bx1), int(y1 + by1)
        partes.append(Balao((px1, py1, int(x1 + bx2), int(y1 + by2)), _contorno(corte, px1, py1), b.confianca, corte))
    return partes


def _mesmo_paragrafo(grupos: list[list]) -> bool:
    """Blocos de linhas deitadas um embaixo do outro, centralizados no mesmo eixo e com vao entre eles de no
    maximo ~1 linha: e um paragrafo so que o _agrupar partiu (entrelinha grande), nao duas falas."""
    blocos = sorted(((min(c[0] for c in g), min(c[1] for c in g), max(c[2] for c in g), max(c[3] for c in g)) for g in grupos),
                    key=lambda b: b[1] + b[3])
    alturas = [c[3] - c[1] for g in grupos for c in g]
    if any(c[3] - c[1] > c[2] - c[0] for g in grupos for c in g):
        return False  # coluna vertical (japones): fica com o criterio de antes
    h = float(np.median(alturas))
    for A, B in zip(blocos, blocos[1:]):
        vao = B[1] - A[3]
        desvio = abs((A[0] + A[2]) / 2 - (B[0] + B[2]) / 2)
        if not (-0.3 * h <= vao <= 1.3 * h) or desvio > 0.15 * min(A[2] - A[0], B[2] - B[0]):
            return False
    return True


def _tem_pescoco(m: np.ndarray, grupos: list[list], x1: int, y1: int) -> bool:
    """O balao (mascara m, canto em x1, y1) afina entre cada par de blocos de texto vizinhos: a largura dele no
    vao entre dois blocos (de cima/de baixo, ou lado a lado) fica bem menor que na altura de cada bloco."""
    blocos = [(min(c[0] for c in g) - x1, min(c[1] for c in g) - y1, max(c[2] for c in g) - x1, max(c[3] for c in g) - y1)
              for g in grupos]
    cx = [(b[0] + b[2]) / 2 for b in blocos]
    cy = [(b[1] + b[3]) / 2 for b in blocos]
    vertical = (max(cy) - min(cy)) >= (max(cx) - min(cx))  # blocos um embaixo do outro
    perfil = m.sum(axis=1) if vertical else m.sum(axis=0)  # largura do balao em cada linha (ou coluna)
    ordem = sorted(range(len(blocos)), key=lambda k: cy[k] if vertical else cx[k])
    a_ini, a_fim = (1, 3) if vertical else (0, 2)
    n = len(perfil)
    for k1, k2 in zip(ordem, ordem[1:]):
        A, B = blocos[k1], blocos[k2]
        ini, fim = max(0, min(n, int(A[a_fim]))), max(0, min(n, int(B[a_ini])))
        if fim <= ini:  # blocos encostados: sem vao para afinar
            return False
        pescoco = float(perfil[ini:fim].min())
        largura = min(float(perfil[max(0, int(A[a_ini])):max(1, int(A[a_fim]))].max(initial=0)),
                      float(perfil[max(0, int(B[a_ini])):max(1, int(B[a_fim]))].max(initial=0)))
        if pescoco >= 0.8 * largura:
            return False
    return True


def _dividir(img: np.ndarray, b: Balao, grupos: list[list[int]], caixas: list) -> list[Balao] | None:
    """Corta um balao em um por bloco de texto, so quando o desenho mostra que sao dois:
    1) uma linha de borda passa entre os blocos (caixas encostadas, um balao por cima do outro);
    2) o balao afina entre eles ("pescoco" de dois baloes ovais grudados).
    Balao inteiro (oval, retangulo) nunca se parte, por mais afastados que estejam os paragrafos."""
    x1, y1, x2, y2 = b.caixa
    m = b.mascara.astype(np.uint8)
    centros = []
    for g in grupos:
        cx = int(np.mean([(caixas[i][0] + caixas[i][2]) / 2 for i in g])) - x1
        cy = int(np.mean([(caixas[i][1] + caixas[i][3]) / 2 for i in g])) - y1
        centros.append((min(max(cx, 0), m.shape[1] - 1), min(max(cy, 0), m.shape[0] - 1)))

    # 1) areas da cor do fundo do balao, separadas pelas linhas do desenho (o texto conta como fundo)
    cinza = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    fundo = np.median(cinza[m > 0])
    claro = (np.abs(cinza.astype(np.int16) - fundo) < 60).astype(np.uint8)
    for g in grupos:
        for i in g:
            a, c_, d, e = caixas[i]
            claro[max(0, c_ - y1):max(0, e - y1), max(0, a - x1):max(0, d - x1)] = 1
    claro = cv2.erode(claro & m, np.ones((3, 3), np.uint8))
    partes = _repartir(b, claro, centros)
    if partes:
        return partes

    # 2) balao conjugado (duas falas no mesmo contorno, sem linha entre elas): cada bloco de texto fica com
    #    a parte do balao mais perto dele, para cada fala ser traduzida e encaixada no seu lado.
    #    Blocos que sao so linhas bem espacadas do mesmo paragrafo (um embaixo do outro, centralizados, vao do
    #    tamanho de uma linha) num balao que nao afina entre eles ficam juntos: num estouro com 5 linhas o
    #    paragrafo virava 3 baloes e o app desenhava 3 falas com letras de tamanhos diferentes
    blocos_cx = [[caixas[i] for i in g] for g in grupos]
    if _mesmo_paragrafo(blocos_cx) and not _tem_pescoco(m, blocos_cx, x1, y1):
        return None
    sementes = np.zeros(m.shape, np.int32)
    for k, g in enumerate(grupos):
        for i in g:
            a, c_, d, e = caixas[i]
            sementes[max(0, c_ - y1):max(0, e - y1), max(0, a - x1):max(0, d - x1)] = k + 1
    sementes[m == 0] = 0
    if len(set(np.unique(sementes)) - {0}) < len(grupos):
        return None
    tem = (sementes > 0).astype(np.uint8)
    _, perto = cv2.distanceTransformWithLabels(1 - tem, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(tem)  # o rotulo de cada semente segue a ordem de varredura (linha a linha)
    tabela = np.zeros(int(perto.max()) + 1, np.int32)
    tabela[1:len(ys) + 1] = sementes[ys, xs]
    mapa = tabela[perto]
    if COLUNAS:
        # EXP: cada parte fica com um pedaco so; ilhas (uma linha cercada pela outra parte) passam para a vizinha
        mapa = np.where(m > 0, mapa, 0)
        for k in range(1, len(grupos) + 1):
            n, rot, est, _ = cv2.connectedComponentsWithStats((mapa == k).astype(np.uint8))
            if n <= 2:
                continue
            maior = 1 + int(np.argmax(est[1:, cv2.CC_STAT_AREA]))
            for c in range(1, n):
                if c == maior:
                    continue
                ilha = rot == c
                borda = cv2.dilate(ilha.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~ilha
                viz = mapa[borda]
                viz = viz[(viz > 0) & (viz != k)]
                if len(viz):
                    mapa[ilha] = np.bincount(viz).argmax()
    partes = []
    for k in range(1, len(grupos) + 1):
        sub = (mapa == k) & (m > 0)
        yy, xx = np.nonzero(sub)
        if len(yy) < 64:
            return None
        bx1, by1, bx2, by2 = xx.min(), yy.min(), xx.max() + 1, yy.max() + 1
        corte = sub[by1:by2, bx1:bx2]
        px1, py1 = int(x1 + bx1), int(y1 + by1)
        partes.append(Balao((px1, py1, int(x1 + bx2), int(y1 + by2)), _contorno(corte, px1, py1), b.confianca, corte))
    return partes


def separar_baloes(img: np.ndarray, baloes: list[Balao], linhas: list[dict]) -> list[Balao]:
    caixas = [caixa_linha(ln) for ln in linhas]
    saida = []
    for b in baloes:
        x1, y1, x2, y2 = b.caixa
        dentro = []
        for i, (lx1, ly1, lx2, ly2) in enumerate(caixas):
            cx, cy = (lx1 + lx2) // 2 - x1, (ly1 + ly2) // 2 - y1
            if 0 <= cy < b.mascara.shape[0] and 0 <= cx < b.mascara.shape[1] and b.mascara[cy, cx]:
                dentro.append(i)
        grupos = _agrupar([caixas[i] for i in dentro])
        if COLUNAS and len(grupos) == 1:
            grupos = _colunas([caixas[i] for i in dentro]) or grupos
        partes = None
        if len(grupos) >= 2:
            partes = _dividir(img, b, [[dentro[i] for i in g] for g in grupos], caixas)
        saida.extend(partes or [b])
    return sorted(saida, key=lambda b: (b.caixa[1], b.caixa[0]))


def _hex(bgr) -> str:
    b, g, r = (int(v) for v in bgr)
    return f"#{r:02x}{g:02x}{b:02x}"


def _degrade(recorte: np.ndarray, buraco: np.ndarray, sigma: float) -> np.ndarray:
    """Preenche o buraco com a media desfocada so dos pixels conhecidos em volta (convolucao normalizada).
    Feito numa copia reduzida (o resultado e liso de qualquer jeito), entao custa pouco mesmo em letra grande."""
    h, w = buraco.shape
    f = max(1, int(sigma / 3))
    pw, ph = max(1, w // f), max(1, h // f)
    peq = cv2.resize(recorte, (pw, ph), interpolation=cv2.INTER_AREA).astype(np.float32)
    conhecido = cv2.resize((~buraco).astype(np.float32), (pw, ph), interpolation=cv2.INTER_AREA)
    conhecido = (conhecido > 0.99).astype(np.float32)  # so pixels reduzidos sem nada de texto
    s0 = max(1.0, sigma / f)
    saida = peq.copy()
    falta = conhecido == 0
    for s in (s0, s0 * 3, s0 * 9, s0 * 27):  # buracos grandes: escalas maiores ate alcancar a borda
        num = cv2.GaussianBlur(peq * conhecido[..., None], (0, 0), s)
        den = cv2.GaussianBlur(conhecido, (0, 0), s)
        ok = falta & (den > 0.02)
        saida[ok] = num[ok] / den[ok][..., None]
        falta &= ~ok
        if not falta.any():
            break
    saida = cv2.GaussianBlur(saida, (0, 0), max(1.0, s0 / 2))
    return np.clip(cv2.resize(saida, (w, h), interpolation=cv2.INTER_LINEAR), 0, 255).astype(np.uint8)


def _distancia_segmento(p, a, b) -> float:
    """Distancia da cor p ate o segmento a-b (borda so suavizada fica em cima dele; contorno de verdade, fora)."""
    p, a, b = (np.asarray(v, np.float32) for v in (p, a, b))
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / max(1e-6, float(np.dot(ab, ab))), 0, 1))
    return float(np.abs(p - (a + t * ab)).max())


def _longe(px: np.ndarray, cor) -> np.ndarray:
    return np.abs(px.astype(np.int16) - np.asarray(cor, np.int16)).max(axis=-1)


def _contorno_letra(rec: np.ndarray, tracos: np.ndarray, dist: np.ndarray, tinta: np.ndarray, outra: np.ndarray,
                    cor, fundo, meia: float) -> tuple[str, int] | None:
    """Contorno de verdade = a outra cor dos tracos, por FORA da tinta e abracando as letras.
    Nao conta: a suavizacao (cinza entre a tinta e o fundo: fica no segmento tinta-fundo), "contorno" da
    cor da tinta, nem reticula/desenho de outra cor que nao fica colado nas letras.
    tinta/outra = as duas cores dos tracos (k-means). Devolve (cor, grossura em px da pagina) ou None."""
    if tinta.sum() < 20 or outra.sum() < 0.15 * tinta.sum():
        return None
    cor_anel = np.median(rec[outra], axis=0)
    if _longe(cor_anel, cor) < 80 or _longe(cor_anel, fundo) < 50 or _distancia_segmento(cor_anel, cor, fundo) <= 60:
        return None
    # por fora: mais perto do fundo que a tinta
    if float(dist[outra].mean()) >= float(dist[tinta].mean()):
        return None
    # abracando: o anel inteiro fica colado na tinta, numa faixa fina (ate ~a grossura do traco) e nao chega
    # na beira do recorte. Placa/balao branco atras do texto, reticula e desenho espalham longe das letras
    # e encostam na beira (medido em 47 candidatos: os 4 contornos de verdade passam, 1 placa preta tambem)
    alcance = int(max(3, min(15, 2.0 * meia))) | 1
    perto = cv2.dilate(tinta.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (alcance, alcance))) > 0
    junto = outra & perto
    if junto.sum() < 0.9 * outra.sum():
        return None
    longe_tinta = cv2.distanceTransform((~tinta).astype(np.uint8), cv2.DIST_L2, 3)
    if float(np.percentile(longe_tinta[outra], 90)) > 1.0 * meia + 0.5:
        return None
    da_cor = _longe(rec, cor_anel) < 60
    if np.concatenate([da_cor[0], da_cor[-1], da_cor[:, 0], da_cor[:, -1]]).mean() > 0.25:
        return None
    beira = tinta & ~(cv2.erode(tinta.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    grossura = max(1, int(round(float(junto.sum()) / max(1, int(beira.sum())))))
    return _hex(cor_anel), grossura


def estilo_linhas(img: np.ndarray, linhas: list[dict], letra: np.ndarray | None = None) -> None:
    """Grava em cada linha a cor da letra ("cor"); se tiver, o contorno ("contorno" e "contorno_px", a
    grossura na pagina original) e, em letra com degrade, a cor do alto e da base ("cor_topo", "cor_base").
    letra = probabilidade de letra por pixel (texto_ctd) ou None: com ela, desenho e reticula em volta das
    letras ficam fora da medida."""
    H, W = img.shape[:2]
    for ln in linhas:
        x1, y1, x2, y2 = caixa_linha(ln)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        grossura_linha = min(x2 - x1, y2 - y1)
        # o fundo vem de uma faixa um pouco FORA da caixa: a borda da propria caixa (justa) passa por dentro
        # das letras grandes, e o "fundo" saia da cor da tinta (cor branca em letra preta)
        f = max(3, int(0.12 * min(x2 - x1, y2 - y1)))
        x1, y1, x2, y2 = max(0, x1 - f), max(0, y1 - f), min(W, x2 + f), min(H, y2 + f)
        rec = img[y1:y2, x1:x2]
        borda = np.concatenate([rec[0], rec[-1], rec[:, 0], rec[:, -1]])
        fundo = np.median(borda, axis=0)
        dif = np.abs(rec.astype(np.int16) - fundo).max(axis=2)
        tracos = (dif > 60).astype(np.uint8)
        # distancia ate o fundo medida com todos os tracos (a tinta fica por dentro do contorno)
        dist = cv2.distanceTransform(tracos, cv2.DIST_L2, 3)
        prob = None
        if letra is not None:
            prob = letra[y1:y2, x1:x2]
            certa = prob > LETRA_MIN
            if certa.sum() >= 0.1 * tracos.sum():  # o detector viu este texto: so o que encosta nas letras
                k = int(max(5, 0.25 * grossura_linha)) | 1
                tracos &= cv2.dilate(certa.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            else:
                prob = None
        if tracos.sum() < 20:
            continue
        # meia grossura tipica do traco (maximos locais da distancia ate o fundo)
        centro = (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8))) & (dist >= 1.5) & (tracos > 0)
        meia = float(np.median(dist[centro])) if centro.sum() >= 10 else 0.0
        miolo = centro & (dist >= 0.7 * meia) & (dist <= 2.0 * meia)
        tinta = outra = None
        if meia >= 2.0 and miolo.sum() >= 10:
            cor = np.median(rec[miolo], axis=0)
            # tracos de duas cores (letra com contorno, ou letra + suavizacao/reticula): a tinta e a cor
            # que fica mais por dentro (mais longe do fundo)
            ys, xs = np.nonzero(tracos)
            px = rec[ys, xs].astype(np.float32)
            passo = max(1, len(px) // 4000)
            _, _, cen = cv2.kmeans(px[::passo], 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0),
                                   2, cv2.KMEANS_PP_CENTERS)
            rot = (((px[:, None, :] - cen[None]) ** 2).sum(axis=2)).argmin(axis=1)
            if min((rot == 0).mean(), (rot == 1).mean()) >= 0.1 and _longe(cen[0], cen[1]) >= 80:
                mascaras = []
                for k in (0, 1):
                    m = np.zeros(tracos.shape, bool)
                    m[ys[rot == k], xs[rot == k]] = True
                    mascaras.append(m)
                # a tinta e a cor que o detector de letras mais ve como letra; sem ele, a mais por dentro
                k = int(np.argmax([float((dist if prob is None else prob)[m].mean()) for m in mascaras]))
                tinta, outra = mascaras[k], mascaras[1 - k]
                cor = np.median(rec[tinta], axis=0)
        else:  # traco fino: sem miolo; a tinta e o que mais difere do fundo (o resto e suavizacao)
            longe = (tracos > 0) & (dif >= np.percentile(dif[tracos > 0], 60))
            cor = np.median(rec[longe], axis=0)
        ln["cor"] = _hex(cor)
        if tinta is not None:  # traco (tinta + contorno) de 4 px ou mais; mais fino nao da para separar
            c = _contorno_letra(rec, tracos, dist, tinta, outra, cor, fundo, meia)
            if c:
                ln["contorno"], ln["contorno_px"] = c
        # degrade: tinta do terco de cima x terco de baixo das letras (so linha deitada; numa coluna
        # vertical o alto e o fim da coluna sao letras diferentes); letra fina nao (a suavizacao muda a cor)
        miolo_t = miolo if tinta is None else (miolo & tinta)
        if (x2 - x1) >= 1.5 * (y2 - y1) and meia >= 2.0 and miolo_t.sum() >= 30:
            ys = np.nonzero(miolo_t)[0]
            a, b = np.percentile(ys, 33), np.percentile(ys, 67)
            topo, base = miolo_t.copy(), miolo_t.copy()
            topo[int(a) + 1:] = False
            base[:int(b)] = False
            if topo.sum() >= 10 and base.sum() >= 10:
                ct, cb = np.median(rec[topo], axis=0), np.median(rec[base], axis=0)
                if _longe(ct, cb) >= 48 and _longe(ct, fundo) >= 60 and _longe(cb, fundo) >= 60:
                    ln["cor_topo"], ln["cor_base"] = _hex(ct), _hex(cb)


def tipo_balao(img: np.ndarray, b: Balao, fundo_hex: str | None) -> str:
    """"caixa" (retangulo: narracao/janela de sistema) ou "fala". (Balao de grito espinhoso nao da para
    separar com seguranca pelo contorno do modelo; o app decide isso pelo texto.)"""
    m = b.mascara.astype(np.uint8)
    area = float(m.sum())
    if area < 100:
        return "fala"
    cont = b.contorno.astype(np.int32).reshape(-1, 1, 2)
    x, y, w, h = cv2.boundingRect(cont)
    per = cv2.arcLength(cont, True)
    cantos = len(cv2.approxPolyDP(cont, 0.02 * per, True))
    return "caixa" if area / max(1.0, w * h) > 0.9 and cantos <= 6 else "fala"


import os
HALO = os.environ.get("EXP_HALO", "0") != "0"  # EXPERIMENTAL
VARRER_SOBRAS = os.environ.get("EXP_SOBRAS", "1") != "0"  # EXPERIMENTAL
DEBUG_SOBRAS = False
LETRA_MIN = 0.3  # probabilidade do detector de letras a partir da qual o pixel e letra


def _so_letras(tracos: np.ndarray, prob: np.ndarray | None, area: np.ndarray) -> np.ndarray:
    """Tracos por diferenca de cor -> so os que sao letra, segundo o detector treinado em manga.
    Fica a letra que o detector viu mais os tracos coloridos colados nela (contorno, brilho); desenho
    longe das letras sai. Se o detector nao viu este texto, fica a diferenca de cor como antes."""
    tracos = tracos > 0
    if prob is None:
        return tracos
    certa = prob > LETRA_MIN
    if (certa & area).sum() < 0.15 * max(1, (tracos & area).sum()):
        return tracos
    # quanto a letra pode "espalhar" (contorno grosso, sombra projetada): proporcional a grossura do traco.
    # Medida nos tracos de verdade dentro da mancha do detector: em onomatopeia grande a mancha e um bloco
    # cheio, a "grossura" dava 40 px e a limpeza apagava as linhas do desenho em volta (borrao cinza no
    # lugar de "STRIP" e das linhas de velocidade)
    tr = (tracos & certa).astype(np.uint8)
    base = tr if tr.sum() >= 20 else certa.astype(np.uint8)
    d = cv2.distanceTransform(base, cv2.DIST_L2, 3)
    grossura = 2.0 * float(np.percentile(d[d > 0], 95)) if (d > 0).any() else 2.0
    k = int(max(9, min(41, 4.0 * grossura))) | 1
    perto = cv2.dilate(certa.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    saida = certa | (tracos & perto)
    # linha de desenho que so passa perto das letras (contorno do rosto, linha de velocidade): o pedaco dela
    # que caia na vizinhanca entrava na limpeza e virava um buraco branco no desenho. Traco que nao encosta
    # em letra nenhuma e fica quase todo fora da vizinhanca nao e letra
    n, rot, st, _ = cv2.connectedComponentsWithStats(tracos.astype(np.uint8), 8)
    if n > 1:
        em_certa = np.bincount(rot[tracos & certa], minlength=n)
        em_perto = np.bincount(rot[tracos & perto], minlength=n)
        desenho = (em_certa == 0) & (em_perto < 0.5 * st[:, cv2.CC_STAT_AREA])
        desenho[0] = False
        saida &= ~desenho[rot]
    # pedacos soltos perto das letras que o detector nao pegou (contorno do ゜, pontinho, "!" fino): entram
    # inteiros se forem pequenos (do tamanho de uma letra) e ficarem quase todos na vizinhanca maior;
    # linha de desenho comprida que passa ali continua de fora
    k2 = int(max(9, min(61, 5.0 * grossura))) | 1
    longe = cv2.dilate(certa.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2))) > 0
    soltos = tracos & ~saida
    if soltos.any():
        n, rot, st, _ = cv2.connectedComponentsWithStats(soltos.astype(np.uint8), 8)
        if n > 1:
            dentro = np.bincount(rot[longe & soltos], minlength=n)
            # tamanho de uma letra = lado menor tipico das manchas do detector
            nc, _, sc, _ = cv2.connectedComponentsWithStats(certa.astype(np.uint8), 8)
            letra_px = float(np.median(np.minimum(sc[1:, 2], sc[1:, 3]))) if nc > 1 else 0.0
            lado = max(8.0, 4.0 * grossura, 0.8 * letra_px)
            ok = (dentro >= 0.9 * st[:, cv2.CC_STAT_AREA]) & (st[:, cv2.CC_STAT_WIDTH] <= lado) &                  (st[:, cv2.CC_STAT_HEIGHT] <= lado)
            ok[0] = False
            saida |= ok[rot]
    return saida


TITULO_MIN = 0.06  # letra (lado menor da linha) a partir de 6% do lado menor da pagina: titulo/logo/onomatopeia


def _marcar_legendas(img: np.ndarray, linhas: list[dict], letra: np.ndarray | None) -> None:
    """Letra enorme fora de balao (logo da serie, titulo, onomatopeia) que nao da para apagar limpo: em cima de
    desenho/textura (a borda da caixa nao e de uma cor so) ou que o detector de letras nao reconhece como
    letra (ai a limpeza apagava todos os tracos da caixa, desenho junto: borrao branco do tamanho da
    onomatopeia; logo apagado pela metade dentro de um retangulo branco). Essas linhas ganham "legenda": true
    e nao sao apagadas (o app mostra a traducao como legenda pequena). Linhas grandes encostadas numa
    marcada (pedacos da mesma onomatopeia) seguem a marcada, para nao sobrar letra cortada ao meio."""
    H, W = img.shape[:2]
    grandes = []
    for ln in linhas:
        if ln.get("balao") is not None:
            continue
        x1, y1, x2, y2 = caixa_linha(ln)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        # altura real da letra: a caixa reta de uma linha inclinada ("I surprise" torto) e bem mais alta que a letra
        (_, _), (rw, rh), _ = cv2.minAreaRect(np.asarray(ln["caixa"], np.float32))
        h = min(rw, rh, y2 - y1, x2 - x1)
        if h < max(40, TITULO_MIN * min(H, W)):
            continue
        # letra de titulo e larga; caixa estreita para tantas letras = texto torto/empilhado, nao logo
        n = max(1, len(str(ln.get("texto", "")).replace(" ", "")))
        if max(rw, rh, x2 - x1) / n < 0.3 * h:
            continue
        grandes.append((ln, (x1, y1, x2, y2)))
        pad = max(2, int(0.2 * h))
        ax1, ay1, ax2, ay2 = max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad)
        recorte = img[ay1:ay2, ax1:ax2].astype(np.int16)
        anel = np.concatenate([recorte[0], recorte[-1], recorte[:, 0], recorte[:, -1]])
        fundo = np.median(anel, axis=0)
        liso = float((np.abs(anel - fundo).max(axis=1) < 30).mean())
        tracos = np.abs(recorte - fundo).max(axis=2) > 48
        viu = letra is not None and (
            ((letra[ay1:ay2, ax1:ax2] > LETRA_MIN) & tracos).sum() >= 0.15 * max(1, int(tracos.sum())))
        # So o que o detector de letras NAO reconhece como letra (logo desenhado, letra-textura): fundo com
        # textura sozinho nao conta, o LaMa refaz; marcar por isso deixava falas e narracoes sem traduzir.
        if not viu:
            ln["legenda"] = True
    mudou = True
    while mudou:
        mudou = False
        for a, ca in grandes:
            if a.get("legenda"):
                continue
            for b, cb in grandes:
                if b.get("legenda") and min(ca[2], cb[2]) > max(ca[0], cb[0]) and min(ca[3], cb[3]) > max(ca[1], cb[1]):
                    a["legenda"] = mudou = True
                    break


def _letras_sobre_desenho(prob: np.ndarray, area: np.ndarray, grossura_linha: int, tracos: np.ndarray) -> np.ndarray:
    """Texto fora de balao em cima de desenho de duas cores (letra preta com halo branco sobre cabelo preto,
    comum no japones): a "diferenca do fundo" marca a caixa quase inteira (o fundo em volta e metade preto,
    metade branco), e o LaMa recebia a coluna toda para refazer (borrao branco por cima do cabelo). Fica so o
    que o detector de letras ve como letra, com uma faixa fina em volta para o halo; se o detector nao viu
    este texto, fica como estava."""
    certa = prob > LETRA_MIN
    if (certa & area).sum() < 0.05 * area.sum():
        return tracos
    k = int(max(5, min(15, 0.15 * grossura_linha))) | 1
    return cv2.dilate(certa.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0


TEXTURA_MIN = 18.0  # detalhe medio (laplaciano) em volta do texto a partir do qual o fundo e "textura"
JANELA_MAX = 640  # textos proximos dividem uma chamada do LaMa enquanto couberem numa janela deste tamanho


def _reconstruir_texturas(limpa: np.ndarray, mexeu: np.ndarray, mascara: np.ndarray,
                          caixas: list[tuple[int, int, int, int]]) -> None:
    """LaMa nos textos sobre textura, juntando os vizinhos numa janela so; sem LaMa, o borrao antigo."""
    if not caixas:
        return
    H, W = limpa.shape[:2]
    grupos: list[list[int]] = []
    for c in sorted(caixas, key=lambda c: (c[1], c[0])):
        for g in grupos:
            nx1, ny1 = min(g[0], c[0]), min(g[1], c[1])
            nx2, ny2 = max(g[2], c[2]), max(g[3], c[3])
            if nx2 - nx1 <= JANELA_MAX and ny2 - ny1 <= JANELA_MAX:
                g[:] = [nx1, ny1, nx2, ny2]
                break
        else:
            grupos.append(list(c))
    for gx1, gy1, gx2, gy2 in grupos:
        # contexto em volta: o modelo precisa ver a textura para continuar o padrao
        folga = max(24, int(0.35 * max(gx2 - gx1, gy2 - gy1)))
        x1, y1 = max(0, gx1 - folga), max(0, gy1 - folga)
        x2, y2 = min(W, gx2 + folga), min(H, gy2 + folga)
        m = mascara[y1:y2, x1:x2]
        if not m.any():
            continue
        feito = None
        try:
            import lama
            feito = lama.preencher(limpa, mascara, (x1, y1, x2, y2))
        except Exception as e:
            print(f"LaMa indisponivel: {e}", flush=True)
        if feito is None:
            grossura = float(cv2.distanceTransform(m, cv2.DIST_L2, 3).max())
            raio = int(min(5, max(3, round(grossura))))
            feito = cv2.inpaint(np.ascontiguousarray(limpa[y1:y2, x1:x2]), m, raio, cv2.INPAINT_TELEA)
        limpa[y1:y2, x1:x2] = feito
        mexeu[y1:y2, x1:x2] |= m


def limpar(img: np.ndarray, baloes: list[Balao], linhas: list[dict],
           letra: np.ndarray | None = None, sinteticos: frozenset = frozenset()) -> tuple[list[dict], list[dict]]:
    """Devolve (cores de cada balao, remendos). Remendo = pedaco da pagina ja sem o texto original.
    letra = probabilidade de letra por pixel (texto_ctd), ou None."""
    H, W = img.shape[:2]
    texto = np.zeros((H, W), np.uint8)
    por_balao: dict[int, np.ndarray] = {}
    alt_linha: dict[int, float] = {}  # altura da maior linha lida em cada balao

    interiores = []
    for b in baloes:
        bw, bh = b.caixa[2] - b.caixa[0], b.caixa[3] - b.caixa[1]
        e = max(3, int(0.03 * min(bw, bh)))
        interiores.append(cv2.erode(b.mascara.astype(np.uint8), np.ones((2 * e + 1, 2 * e + 1), np.uint8)))

    _marcar_legendas(img, linhas, letra)
    for ln in linhas:
        if ln.get("legenda"):
            continue  # titulo/logo/onomatopeia que nao da para apagar limpo: fica como esta
        x1, y1, x2, y2 = caixa_linha(ln)
        # grossura da linha = o lado menor (texto vertical tem caixa alta e fina; usar a altura dela fazia a
        # folga passar de 100 px e apagar o desenho dos quadros ao lado)
        h = max(1, min(y2 - y1, x2 - x1))
        pad = max(2, int(0.2 * h))
        ax1, ay1, ax2, ay2 = max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad)
        if ax2 <= ax1 or ay2 <= ay1:
            continue
        caixa = np.zeros((ay2 - ay1, ax2 - ax1), np.uint8)
        cv2.fillPoly(caixa, [np.asarray(ln["caixa"], np.int32) - np.array([ax1, ay1])], 1)
        caixa = cv2.dilate(caixa, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8))
        i = ln.get("balao")
        if i is not None:
            alt_linha[i] = max(alt_linha.get(i, 0.0), float(h))
            # dentro do balao: apaga a caixa toda da linha, mas so no miolo do balao (a borda fica intacta)
            b = baloes[i]
            inter = np.zeros_like(caixa)
            ox1, oy1 = max(ax1, b.caixa[0]), max(ay1, b.caixa[1])
            ox2, oy2 = min(ax2, b.caixa[2]), min(ay2, b.caixa[3])
            if ox2 > ox1 and oy2 > oy1:
                inter[oy1 - ay1:oy2 - ay1, ox1 - ax1:ox2 - ax1] = \
                    interiores[i][oy1 - b.caixa[1]:oy2 - b.caixa[1], ox1 - b.caixa[0]:ox2 - b.caixa[0]]
            alvo = caixa & inter
            # pedaco da linha que passa da borda do balao (texto em cima do contorno ou meio coberto pelo
            # quadro vizinho): ali apaga so os tracos das letras, e so dentro da caixa exata da linha
            exata = np.zeros_like(caixa)
            cv2.fillPoly(exata, [np.asarray(ln["caixa"], np.int32) - np.array([ax1, ay1])], 1)
            sobra = exata & (1 - inter)
            if sobra.any() and i not in sinteticos:  # balao sintetico: nada fora da area que ele achou
                recorte = img[ay1:ay2, ax1:ax2].astype(np.int16)
                anel = np.concatenate([recorte[0], recorte[-1], recorte[:, 0], recorte[:, -1]])
                tracos = np.abs(recorte - np.median(anel, axis=0)).max(axis=2) > 48
                p = None if letra is None else letra[ay1:ay2, ax1:ax2]
                tracos = _so_letras(tracos, p, sobra > 0).astype(np.uint8)
                texto[ay1:ay2, ax1:ax2] |= cv2.dilate(tracos, np.ones((3, 3), np.uint8)) & sobra
            if ox2 > ox1 and oy2 > oy1:  # guardado no recorte do balao (nao na pagina inteira)
                bx1, by1 = b.caixa[0], b.caixa[1]
                local = por_balao.setdefault(i, np.zeros(interiores[i].shape, np.uint8))
                local[oy1 - by1:oy2 - by1, ox1 - bx1:ox2 - bx1] |= alvo[oy1 - ay1:oy2 - ay1, ox1 - ax1:ox2 - ax1]
        else:
            # fora de balao: so os tracos (o que difere do fundo em volta), para nao borrar o desenho
            recorte = img[ay1:ay2, ax1:ax2].astype(np.int16)
            anel = np.concatenate([recorte[0], recorte[-1], recorte[:, 0], recorte[:, -1]])
            fundo = np.median(anel, axis=0)
            tracos = np.abs(recorte - fundo).max(axis=2) > 48
            p = None if letra is None else letra[ay1:ay2, ax1:ax2]
            if p is not None and tracos[caixa > 0].mean() > 0.6:
                tracos = _letras_sobre_desenho(p, caixa > 0, h, tracos)
            tracos = _so_letras(tracos, p, caixa > 0).astype(np.uint8)
            alvo = cv2.dilate(tracos, np.ones((5, 5), np.uint8)) & caixa
        texto[ay1:ay2, ax1:ax2] |= alvo

    limpa = img.copy()
    mexeu = np.zeros((H, W), np.uint8)  # pixels trocados (para recortar os remendos sem comparar a pagina toda)
    cores = []
    for i, b in enumerate(baloes):
        x1, y1, x2, y2 = b.caixa
        miolo = interiores[i] > 0
        if i not in por_balao:
            cores.append({})  # sem texto: o app nao usa a cor deste balao
            continue
        so_texto = por_balao[i] > 0
        regiao = img[y1:y2, x1:x2]
        fundo_px = regiao[miolo & ~so_texto]
        if len(fundo_px) < 16:
            cores.append({})
            continue
        fundo = np.median(fundo_px[::max(1, len(fundo_px) // 20000)], axis=0)  # amostra basta para a mediana
        cor = {"fundo": _hex(fundo)}
        letras = regiao[so_texto]
        if len(letras):
            longe = letras[np.abs(letras.astype(np.int16) - fundo).max(axis=1) > 80]
            if len(longe) >= 16:
                cor["texto"] = _hex(np.median(longe[::max(1, len(longe) // 20000)], axis=0))
        cores.append(cor)
        if not so_texto.any():
            continue
        if VARRER_SOBRAS and letra is not None and alt_linha.get(i):
            # EXPERIMENTAL. Sobras: letra que ficou no miolo do balao sem nenhuma linha lida por cima ("I-I" que
            # o leitor nao leu, pingo, ponta de letra inclinada fora da caixa da linha). O balao vai receber a
            # traducao: letra original que sobra nele e erro. Entra na limpeza o traco solto (nao encosta na
            # beira do miolo, como faz o desenho que invade o balao), do tamanho de uma letra, que o detector
            # de letras reconhece como letra.
            tinta = ((np.abs(regiao.astype(np.int16) - fundo).max(axis=2) > 60) & miolo & ~so_texto).astype(np.uint8)
            ns, rs, ss, _ = cv2.connectedComponentsWithStats(tinta, 8)
            if ns > 1:
                prob = letra[y1:y2, x1:x2][:miolo.shape[0], :miolo.shape[1]] > 0.5
                beira = miolo & ~(cv2.erode(miolo.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
                lado = 1.5 * alt_linha[i]
                ok = (ss[:, cv2.CC_STAT_WIDTH] <= lado) & (ss[:, cv2.CC_STAT_HEIGHT] <= lado)
                ok &= np.bincount(rs[prob], minlength=ns) >= 0.3 * ss[:, cv2.CC_STAT_AREA]
                ok &= np.bincount(rs[beira], minlength=ns) == 0
                ok[0] = False
                # traco da grossura das letras lidas neste balao: mancha cheia (ponta de cabelo, sombra) que o
                # detector de letras confunde com letra e mais grossa que qualquer letra do texto
                lidas = ((np.abs(regiao.astype(np.int16) - fundo).max(axis=2) > 60) & so_texto).astype(np.uint8)
                dl = cv2.distanceTransform(lidas, cv2.DIST_L2, 3)
                meia_txt = float(np.percentile(dl[dl > 0], 95)) if (dl > 0).any() else 0.0
                dt = cv2.distanceTransform(tinta, cv2.DIST_L2, 3)
                for k in np.nonzero(ok)[0]:
                    meia = float(dt[rs == k].max())
                    if DEBUG_SOBRAS:
                        print(f"    sobra balao {i}: {ss[k][:4]} meia {meia:.1f} texto {meia_txt:.1f}")
                    if meia > 1.3 * meia_txt + 0.5:
                        ok[k] = False
                sobra = ok[rs]
                if sobra.any() and sobra.sum() <= 0.6 * int(so_texto.sum()):
                    sobra = (cv2.dilate(sobra.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & miolo & ~so_texto
                    so_texto = so_texto | sobra
                    texto[y1:y2, x1:x2][sobra] = 1
        # desenho que invade a area do texto (cabelo, mao, borda quebrada): tracos escuros que ficam
        # quase todos FORA das linhas de texto nao sao letra; nao apaga nem borra
        dif = np.abs(regiao.astype(np.int16) - fundo).max(axis=2)
        tracos = ((dif > 60) & miolo).astype(np.uint8)
        n, rot, stats, _ = cv2.connectedComponentsWithStats(tracos, 8)
        if n > 1:
            dentro = np.bincount(rot[so_texto], minlength=n)
            arte = np.zeros(n, bool)
            arte[1:] = dentro[1:] < 0.7 * stats[1:, cv2.CC_STAT_AREA]
            # balao que nao e de uma cor so (degrade do branco ao escuro): o "traco" gigante que ocupa boa
            # parte do miolo e o proprio fundo do balao, nao desenho invadindo; antes ele tirava todas as
            # letras da limpeza (nenhum remendo, e o app cobria o balao com uma caixa cinza)
            fora_txt = miolo & ~so_texto
            if (np.abs(regiao[fora_txt].astype(np.int16) - fundo).max(axis=1) < 40).mean() < 0.6:
                arte[1:] &= stats[1:, cv2.CC_STAT_AREA] < 0.3 * max(1, int(miolo.sum()))
            if arte.any():
                proibido = cv2.dilate(arte[rot].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                tirar = so_texto & proibido
                so_texto &= ~proibido
                texto[y1:y2, x1:x2][tirar] = 0
        # cada mancha de texto: se em volta dela e so a cor do balao, pinta liso; senao reconstroi (inpaint)
        n, rot, stats, _ = cv2.connectedComponentsWithStats(so_texto.astype(np.uint8), 8)
        rh, rw = so_texto.shape
        for k in range(1, n):
            cx, cy, cw, ch = stats[k][:4]
            a1, b1, a2, b2 = max(0, cx - 4), max(0, cy - 4), min(rw, cx + cw + 4), min(rh, cy + ch + 4)
            mancha = rot[b1:b2, a1:a2] == k
            anel = cv2.dilate(mancha.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            anel &= ~so_texto[b1:b2, a1:a2] & miolo[b1:b2, a1:a2]
            if anel.sum() < 8:
                continue
            vizinhos = regiao[b1:b2, a1:a2][anel]
            cor_local = np.median(vizinhos, axis=0)
            liso = (np.abs(vizinhos.astype(np.int16) - cor_local).max(axis=1) < 30).mean()
            if liso >= 0.85:
                limpa[y1 + b1:y1 + b2, x1 + a1:x1 + a2][mancha] = cor_local.astype(np.uint8)
                texto[y1 + b1:y1 + b2, x1 + a1:x1 + a2][mancha] = 0  # ja resolvido
                mexeu[y1 + b1:y1 + b2, x1 + a1:x1 + a2][mancha] = 1

    # o que sobrou (degrade, caixa colorida, arte): apaga so o desenho das letras (o que difere do fundo
    # em volta) e reconstroi esses pixels a partir dos vizinhos; a area em volta fica intacta (sem borrao)
    em_balao = np.zeros((H, W), bool)  # area de todos os baloes (a faixa em volta da letra nao entra neles)
    for b in baloes:
        bx1, by1, bx2, by2 = b.caixa
        em_balao[by1:by2, bx1:bx2] |= b.mascara[:by2 - by1, :bx2 - bx1]
    texturas: list[tuple[int, int, int, int]] = []
    mascara_lama = np.zeros((H, W), np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(texto, np.ones((7, 7), np.uint8)), 8)
    for k in range(1, n):
        x, y, w, h = stats[k][:4]
        x1, y1, x2, y2 = max(0, x - 14), max(0, y - 14), min(W, x + w + 14), min(H, y + h + 14)
        m = texto[y1:y2, x1:x2] > 0
        if not m.any():
            continue
        rec = limpa[y1:y2, x1:x2]
        anel = (cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~m
        fora = rec[anel] if anel.sum() >= 8 else rec[~m]
        if len(fora) == 0:
            continue
        fundo = np.median(fora[::max(1, len(fora) // 5000)], axis=0)
        letras = np.abs(rec.astype(np.int16) - fundo).max(axis=2) > 32
        letras = _so_letras(letras, None if letra is None else letra[y1:y2, x1:x2], m) & m
        if not letras.any():
            continue
        # 2 px a mais em volta: pega a suavizacao/brilho da letra (senao fica um "fantasma" claro)
        alvo = cv2.dilate(letras.astype(np.uint8), np.ones((5, 5), np.uint8)) & m.astype(np.uint8)
        # fundo colorido ou escuro (webtoon, capa, creditos): a letra costuma ter sombra/contorno com cor
        # parecida com o fundo, que fica fora de "alvo"; ai qualquer preenchimento puxa a cor dela para
        # dentro da letra (fantasma escuro com o formato das letras). Entra uma faixa em volta, da grossura
        # do traco; dentro de balao, so ate onde ja era area de texto (a borda do balao fica intacta).
        # Em manga preto e branco a faixa so fazia o LaMa redesenhar arte a toa: fica so a letra.
        g = 2.0 * float(cv2.distanceTransform(alvo, cv2.DIST_L2, 3).max())
        anel = (cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~m
        zona = alvo
        colorido = float(cv2.cvtColor(rec, cv2.COLOR_BGR2HSV)[..., 1].mean()) > 25
        escuro = anel.sum() >= 8 and float(np.median(cv2.cvtColor(rec, cv2.COLOR_BGR2GRAY)[anel])) < 90
        # EXPERIMENTAL. Letra com halo/contorno (branco em volta de letra preta sobre reticula): a faixa colada
        # na letra tem cor diferente do fundo mais longe. Apagando so a letra, o halo sobra como um fantasma
        # com o formato do texto. Com halo, a faixa entra na reconstrucao.
        halo = False
        if HALO and g >= 3 and not (colorido or escuro):
            k1, k2, k3 = (int(0.8 * g) | 1), (int(2.0 * g) | 1), (int(3.2 * g) | 1)
            d1 = cv2.dilate(alvo, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k1, k1))) > 0
            d2 = cv2.dilate(alvo, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2))) > 0
            d3 = cv2.dilate(alvo, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k3, k3))) > 0
            colado, longe_ = d1 & (alvo == 0), d3 & ~d2
            if colado.sum() >= 20 and longe_.sum() >= 20:
                ca, cl = np.median(rec[colado], axis=0), np.median(rec[longe_], axis=0)
                halo = float(np.abs(ca.astype(np.int16) - cl.astype(np.int16)).max()) > 40
        if colorido or escuro or halo:
            kk = int(max(5, min(25, 1.2 * g))) | 1
            zona = cv2.dilate(alvo, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
            zona &= (m | ~em_balao[y1:y2, x1:x2]).astype(np.uint8)
            anel = (cv2.dilate(zona, np.ones((7, 7), np.uint8)) > 0) & (zona == 0) & ~m
        if anel.sum() >= 8:
            fundo = np.median(rec[anel][::max(1, int(anel.sum()) // 5000)], axis=0)
        # fundo de uma cor so em volta (etiqueta preta, caixa colorida): pinta liso com essa cor; nem o
        # LaMa nem o borrao (o LaMa deixava o miolo de etiquetas pretas acinzentado)
        # Fora de balao so com a volta toda de uma cor: em papel branco com linhas de desenho (velocidade,
        # contorno) a volta passava de 80% e o desenho dentro da mascara virava uma nuvem branca lisa
        uniforme = 0.8 if em_balao[y1:y2, x1:x2][m].mean() >= 0.5 else 0.97
        if anel.sum() >= 8 and (np.abs(rec[anel].astype(np.int16) - fundo).max(axis=1) < 30).mean() >= uniforme:
            limpa[y1:y2, x1:x2][zona > 0] = fundo.astype(np.uint8)
            mexeu[y1:y2, x1:x2] |= zona
            continue
        # fundo com textura (reticula, brilho, desenho) ou letra grande: o LaMa redesenha melhor que o
        # borrao; vai numa lista e e feito junto com os vizinhos, depois deste laco
        cinza = cv2.cvtColor(rec, cv2.COLOR_BGR2GRAY)
        detalhe = float(np.abs(cv2.Laplacian(cinza, cv2.CV_16S, ksize=3))[anel].mean()) if anel.sum() >= 8 else 0.0
        if detalhe >= TEXTURA_MIN or zona is not alvo:
            texturas.append((x1, y1, x2, y2))
            mascara_lama[y1:y2, x1:x2] |= zona
            continue
        raio = int(min(5, max(3, round(g / 2))))
        limpa[y1:y2, x1:x2] = cv2.inpaint(np.ascontiguousarray(rec), zona, raio, cv2.INPAINT_TELEA)
        mexeu[y1:y2, x1:x2] |= zona

    _reconstruir_texturas(limpa, mexeu, mascara_lama, texturas)

    # remendos: retangulos em volta de tudo que mudou
    n, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(mexeu, np.ones((9, 9), np.uint8)), 8)
    remendos = []
    for k in range(1, n):
        x, y, w, h = stats[k][:4]
        x1, y1, x2, y2 = max(0, x - 2), max(0, y - 2), min(W, x + w + 2), min(H, y + h + 2)
        ok, png = cv2.imencode(".png", limpa[y1:y2, x1:x2])
        if ok:
            remendos.append({"caixa": [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
                             "png": base64.b64encode(png.tobytes()).decode("ascii")})
    return cores, remendos
