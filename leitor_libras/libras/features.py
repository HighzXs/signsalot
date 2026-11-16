"""Etapa 3 — transforma os 21 pontos da mão em números para o classificador.

O MediaPipe devolve 21 pontos (x, y, z) por mão. Usados crus, o modelo
aprenderia "onde a mão estava na tela" em vez de "qual é o formato da mão".
Aqui tiramos o que não importa (posição, distância da câmera, mão esquerda ou
direita) e mantemos o que importa (formato dos dedos e orientação da palma).
"""

from itertools import combinations

import numpy as np

# Se a receita abaixo mudar, aumente este número: modelos antigos passam a ser
# recusados em vez de dar respostas erradas em silêncio.
VERSAO_FEATURES = 1

N_PONTOS = 21
PULSO = 0
BASE_MEDIO = 9                  # articulação onde o dedo médio encontra a palma
PONTAS = (4, 8, 12, 16, 20)     # polegar, indicador, médio, anelar, mínimo

# Cada dedo como uma corrente de pontos, do pulso até a ponta.
DEDOS = (
    (0, 1, 2, 3, 4),
    (0, 5, 6, 7, 8),
    (0, 9, 10, 11, 12),
    (0, 13, 14, 15, 16),
    (0, 17, 18, 19, 20),
)
NOMES_DEDOS = ("polegar", "indicador", "medio", "anelar", "minimo")
PARES_DE_PONTAS = tuple(combinations(PONTAS, 2))  # 10 pares

TAMANHO_MINIMO = 1e-6  # mão "de tamanho zero" = detecção quebrada


def para_pixels(pontos, largura, altura):
    """Converte os pontos do MediaPipe (0 a 1) para uma escala de pixels.

    Por quê: o MediaPipe divide x pela largura e y pela altura da imagem. Numa
    imagem 640x480, "0,1 em x" e "0,1 em y" são tamanhos diferentes, e a mão
    ficaria achatada. Voltando para pixels, ela recupera a proporção real.
    O z do MediaPipe usa a mesma escala do x, por isso também vai pela largura.
    """
    pontos = np.asarray(pontos, dtype=np.float64)
    return pontos * np.array([largura, altura, largura], dtype=np.float64)


def normalizar_mao(pontos, largura, altura, lado):
    """Devolve a mão (21, 3) independente de posição, distância e lado.

    Devolve None se a detecção for inválida (mão com tamanho zero).
    """
    px = para_pixels(pontos, largura, altura).reshape(N_PONTOS, 3)

    # Tamanho da mão = osso da palma (pulso -> base do dedo médio), em 3D.
    # Por quê esse osso: ele não muda quando os dedos abrem ou fecham.
    # Por quê 3D: se a mão inclina para a câmera, o osso "encolhe" na imagem,
    # e a profundidade (z) compensa essa perda.
    tamanho = float(np.linalg.norm(px[BASE_MEDIO] - px[PULSO]))
    if not np.isfinite(tamanho) or tamanho < TAMANHO_MINIMO:
        return None

    # 1) Pulso vira a origem: a posição da mão na tela deixa de importar.
    # 2) Dividir pelo tamanho: mão perto ou longe da câmera dá o mesmo resultado.
    mao = (px - px[PULSO]) / tamanho

    # 3) Mão esquerda é espelhada para parecer direita. Canhotos fazem os
    #    sinais espelhados; assim um único modelo serve para as duas mãos.
    if lado == "esquerda":
        mao[:, 0] = -mao[:, 0]

    # De propósito NÃO giramos a mão para "ficar em pé": a orientação da palma
    # é um dos parâmetros de Libras (ex.: U aponta para cima, N para baixo).
    return mao


def _distancias_entre_pontas(mao):
    """Distância entre cada par de pontas de dedos (10 números).

    Por quê: muitas letras diferem em "quais dedos se tocam" (ex.: O, F, S, T).
    Uma árvore de decisão enxerga isso bem melhor numa distância pronta do que
    comparando coordenadas soltas.
    """
    return np.array([np.linalg.norm(mao[a] - mao[b]) for a, b in PARES_DE_PONTAS])


def _dobras_dos_dedos(mao):
    """Quanto cada articulação está dobrada (15 números, 3 por dedo).

    Valor = cosseno do ângulo entre dois ossos seguidos:
    1 = dedo esticado; perto de -1 = totalmente dobrado.
    Por quê: a dobra não muda quando a mão gira, então ajuda a separar o
    "formato" da "orientação".
    """
    dobras = []
    for dedo in DEDOS:
        for a, b, c in zip(dedo, dedo[1:], dedo[2:]):
            osso1 = mao[b] - mao[a]
            osso2 = mao[c] - mao[b]
            norma = np.linalg.norm(osso1) * np.linalg.norm(osso2)
            dobras.append(float(osso1 @ osso2) / norma if norma > TAMANHO_MINIMO else 1.0)
    return np.array(dobras)


def extrair_features(pontos, largura, altura, lado):
    """Dos 21 pontos crus para o vetor de 88 números usado pelo modelo.

    pontos: (21, 3) como o MediaPipe devolve (x e y de 0 a 1).
    lado:   "direita" ou "esquerda".
    Devolve None se a mão for inválida.
    """
    mao = normalizar_mao(pontos, largura, altura, lado)
    if mao is None:
        return None
    features = np.concatenate([
        mao.ravel(),                    # 63: formato + orientação
        _distancias_entre_pontas(mao),  # 10: quais dedos se tocam
        _dobras_dos_dedos(mao),         # 15: quanto cada dedo dobra
    ])
    if not np.all(np.isfinite(features)):
        return None
    return features.astype(np.float32)


# Nomes das colunas, para inspecionar o modelo (ex.: importância das features).
NOMES_FEATURES = (
    [f"{eixo}{i}" for i in range(N_PONTOS) for eixo in "xyz"]
    + [f"dist_{a}_{b}" for a, b in PARES_DE_PONTAS]
    + [f"dobra_{nome}_{n}" for nome in NOMES_DEDOS for n in (1, 2, 3)]
)
N_FEATURES = len(NOMES_FEATURES)  # 88
