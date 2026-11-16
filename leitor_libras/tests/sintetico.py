"""Mãos "de mentira" para testar o projeto sem webcam.

Importante: estes dados servem para conferir se o CÓDIGO funciona (contas,
arquivos, treino, avaliação). Eles não dizem nada sobre a acurácia real com
mãos de verdade.
"""

from datetime import datetime

import numpy as np

from libras.dados import Amostra


def formato_base(semente):
    """Um "formato de mão" aleatório em pixels, com o pulso na origem.

    O osso da palma (pulso -> ponto 9) mede sempre 100 px.
    """
    gerador = np.random.default_rng(semente)
    pontos = gerador.normal(0.0, 60.0, size=(21, 3))
    pontos[0] = 0.0
    pontos[9] = (0.0, -100.0, 0.0)
    return pontos


def para_mediapipe(pontos_px, largura=640, altura=480, centro=(320.0, 240.0), escala=1.0):
    """Coloca o formato na imagem e devolve no formato do MediaPipe (0 a 1)."""
    px = pontos_px * escala
    px = px + np.array([centro[0], centro[1], 0.0])
    return px / np.array([largura, altura, largura], dtype=np.float64)


def criar_amostras(letras="ABCDEF", pessoas=("ana", "bia", "caio"), por_letra=30, semente=0):
    """Cria amostras sintéticas: cada letra é um formato; cada pessoa tem
    um "jeito" próprio (mão um pouco diferente), como acontece de verdade."""
    gerador = np.random.default_rng(semente)
    amostras = []
    for indice_pessoa, pessoa in enumerate(pessoas):
        for indice_letra, letra in enumerate(letras):
            base = formato_base(1000 + indice_letra)
            jeito = gerador.normal(0.0, 4.0, size=(21, 3))
            jeito[[0, 9]] = 0.0
            for _ in range(por_letra):
                ruido = gerador.normal(0.0, 2.0, size=(21, 3))
                ruido[0] = 0.0
                pontos = para_mediapipe(
                    base + jeito + ruido,
                    centro=(gerador.uniform(150, 490), gerador.uniform(120, 360)),
                    escala=gerador.uniform(0.6, 1.5),
                )
                amostras.append(Amostra(
                    letra=letra, pessoa=pessoa, sessao=f"sessao{indice_pessoa}",
                    condicao="sintetico", mao="direita", largura=640, altura=480,
                    momento=datetime(2026, 1, 1).isoformat(), pontos=pontos,
                ))
    return amostras


def posicao_do_gesto(sinal, u):
    """Posição do pulso (em tamanhos de mão) com a fração u do gesto feita (0 a 1)."""
    if sinal == "Z":   # direita, diagonal para baixo-esquerda, direita
        if u < 1 / 3:
            return np.array([3 * u * 2.0, 0.0])
        if u < 2 / 3:
            v = 3 * (u - 1 / 3)
            return np.array([2.0 - 2.0 * v, 2.0 * v])
        return np.array([3 * (u - 2 / 3) * 2.0, 2.0])
    if sinal == "J":   # desce e faz a curva para a esquerda
        if u < 0.6:
            return np.array([0.0, u / 0.6 * 2.0])
        angulo = (u - 0.6) / 0.4 * np.pi / 2
        return np.array([-1.0 + np.cos(angulo), 2.0 + np.sin(angulo)])
    return np.array([0.0, 0.0])   # NADA: mão parada


def _montar_sequencia(sinal, tempos, inicio_gesto, duracao_gesto, gerador, largura=640, altura=480):
    """Mão parada, depois o gesto, depois parada de novo — como numa gravação real."""
    base = formato_base(7)
    escala = gerador.uniform(0.4, 0.7)
    centro = np.array([gerador.uniform(250, 390), gerador.uniform(150, 250)])
    pontos = []
    for t in tempos:
        u = float(np.clip((t - inicio_gesto) / duracao_gesto, 0.0, 1.0))
        tremor = gerador.normal(0.0, 0.02, size=2)
        pulso = centro + (posicao_do_gesto(sinal, u) + tremor) * 100.0 * escala
        ruido = gerador.normal(0.0, 1.0, size=(21, 3))
        ruido[0] = 0.0
        pontos.append(para_mediapipe(base + ruido, largura, altura, centro=pulso, escala=escala))
    return np.asarray(tempos, dtype=np.float64), np.stack(pontos)


def criar_sequencia(sinal, gerador, n_frames=36, duracao=1.5):
    """Uma gravação sintética de 1,5 s: (tempos, pontos).

    O gesto começa depois de um pequeno atraso (tempo de reação da pessoa) e
    dura cerca de 1 s, como acontece na captura de verdade.
    """
    tempos = np.sort(gerador.uniform(0.0, duracao, size=n_frames))
    tempos[0], tempos[-1] = 0.0, duracao
    return _montar_sequencia(sinal, tempos, gerador.uniform(0.1, 0.4), gerador.uniform(0.8, 1.0), gerador)


def criar_fluxo(sinal, gerador, antes=1.0, duracao_gesto=0.9, depois=1.5, fps=30):
    """Um trecho contínuo de "webcam": mão parada, gesto, mão parada."""
    tempos = np.arange(0.0, antes + duracao_gesto + depois, 1.0 / fps)
    return _montar_sequencia(sinal, tempos, antes, duracao_gesto, gerador)
