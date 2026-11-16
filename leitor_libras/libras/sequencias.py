"""Fase 2 — sinais com movimento (J, Z e, mais tarde, sinais simples).

Um frame parado não distingue "I" de "J": a diferença está no caminho que a
mão percorre. Aqui cada exemplo é uma JANELA de 30 passos (~1,5 s) e o
modelo é uma rede recorrente pequena (GRU), que lê os passos em ordem.

Este arquivo não depende do PyTorch; só quem treina ou usa a rede importa
libras/rede_movimento.py.

AVISO: esta fase foi testada apenas com trajetórias sintéticas. Ela só
passa a valer de verdade depois de gravar sequências reais.
"""

from collections import Counter, deque
from pathlib import Path

import numpy as np

from . import config
from .features import BASE_MEDIO, N_PONTOS, PULSO, TAMANHO_MINIMO, para_pixels

VERSAO_SEQUENCIAS = 1

N_PASSOS = 30        # passos por janela, depois de reamostrar
DURACAO = 1.5        # segundos de cada janela
MINIMO_FRAMES = 12   # com menos frames que isso a janela é descartada
N_FEATURES_PASSO = N_PONTOS * 3 + 2  # 63 do formato da mão + 2 da velocidade
PASSOS_PARADA = 5    # últimos 5 passos (0,25 s): usados para ver se a mão parou

# Classe para "nenhum sinal com movimento". Sem ela a rede seria obrigada a
# responder J ou Z para QUALQUER movimento da mão.
CLASSE_NADA = "NADA"
SINAIS_PADRAO = ("J", "Z", CLASSE_NADA)


def reamostrar(tempos, valores, n_passos=N_PASSOS, duracao=None):
    """Reescreve a sequência com n_passos instantes igualmente espaçados.

    Por quê: uma webcam grava a 30 quadros/s, outra a 15, e o computador às
    vezes engasga. Interpolando pelo relógio, a rede sempre recebe 30 passos
    com o mesmo intervalo de tempo entre eles, em qualquer máquina.

    Com duracao, a grade cobre exatamente os últimos `duracao` segundos. Se
    a sequência for mais curta, o começo repete o primeiro frame (como se a
    mão estivesse parada antes).
    """
    tempos = np.asarray(tempos, dtype=np.float64)
    valores = np.asarray(valores, dtype=np.float64)
    plano = valores.reshape(len(tempos), -1)
    inicio = tempos[0] if duracao is None else tempos[-1] - duracao
    alvos = np.linspace(inicio, tempos[-1], n_passos)
    # np.interp repete o valor da ponta para instantes fora da gravação.
    colunas = [np.interp(alvos, tempos, plano[:, j]) for j in range(plano.shape[1])]
    return np.column_stack(colunas).reshape((n_passos,) + valores.shape[1:])


def features_da_sequencia(tempos, pontos, largura, altura, lado):
    """Transforma uma sequência de mãos em uma tabela (30, 65) para a GRU.

    tempos: (T,) instantes em segundos; pontos: (T, 21, 3) crus do MediaPipe.
    Devolve None se a sequência for curta ou inválida.
    """
    tempos = np.asarray(tempos, dtype=np.float64)
    if len(tempos) < MINIMO_FRAMES or tempos[-1] - tempos[0] <= 0:
        return None

    px = para_pixels(pontos, largura, altura)       # (T, 21, 3)
    if lado == "esquerda":
        # Espelha a imagem inteira: formato E trajetória ficam como os de
        # uma mão direita.
        px[..., 0] = largura - px[..., 0]
    px = reamostrar(tempos, px, duracao=DURACAO)     # (30, 21, 3)

    pulso = px[:, PULSO, :]                          # (30, 3)
    tamanhos = np.linalg.norm(px[:, BASE_MEDIO, :] - pulso, axis=1)
    if not np.all(np.isfinite(tamanhos)) or np.any(tamanhos < TAMANHO_MINIMO):
        return None

    # Formato da mão em cada passo: mesma normalização das letras paradas
    # (pulso na origem, dividido pelo tamanho da mão).
    formato = (px - pulso[:, None, :]) / tamanhos[:, None, None]

    # O formato perdeu "para onde a mão foi". Devolvemos isso como velocidade
    # do pulso entre passos, medida em tamanhos de mão (não em pixels), para
    # não depender da distância da câmera.
    velocidade = np.zeros((N_PASSOS, 2))
    velocidade[1:] = (pulso[1:, :2] - pulso[:-1, :2]) / np.median(tamanhos)

    return np.concatenate([formato.reshape(N_PASSOS, -1), velocidade], axis=1).astype(np.float32)


def _extensao_por_ponto(features):
    """Quanto cada um dos 21 pontos se deslocou no trecho, em tamanhos de mão."""
    # Somando as velocidades recuperamos o caminho do pulso; somando o
    # formato, o caminho de cada ponto da mão.
    pulso = np.cumsum(features[:, -2:], axis=0)
    pontos = features[:, :-2].reshape(len(features), N_PONTOS, 3)[:, :, :2] + pulso[:, None, :]
    return np.linalg.norm(pontos.max(axis=0) - pontos.min(axis=0), axis=1)


def amplitude_do_movimento(features):
    """Deslocamento do ponto que MAIS se mexeu: "aconteceu algum gesto?".

    Por quê olhar todos os pontos e não só o pulso: no J o pulso quase não
    sai do lugar; quem desenha a letra é a ponta do dedo mínimo.
    """
    return float(_extensao_por_ponto(features).max())


def movimento_medio(features):
    """Deslocamento MÉDIO dos pontos: usado para ver se a mão está parada.

    Por quê a média: o tremor do detector mexe um ponto ou outro; a média
    só sobe quando a mão inteira está se movendo.
    """
    return float(_extensao_por_ponto(features).mean())


def deslocar_no_tempo(features, passos):
    """Atrasa (passos > 0) ou adianta (passos < 0) o gesto dentro da janela.

    Por quê: no tempo real o gesto nunca cai exatamente na mesma posição da
    janela que nas gravações. Treinando com cópias deslocadas, a rede aprende
    que "um Z um pouco mais cedo ou mais tarde" continua sendo Z.
    As pontas que sobram são preenchidas com a mão parada.
    """
    if passos == 0:
        return features
    saida = np.empty_like(features)
    if passos > 0:
        saida[passos:] = features[:-passos]
        saida[:passos] = features[0]       # o 1º passo já tem velocidade zero
    else:
        saida[:passos] = features[-passos:]
        saida[passos:] = features[-1]
        saida[passos:, -2:] = 0.0          # mão parada no fim
        saida[0, -2:] = 0.0                # por convenção o 1º passo não tem velocidade
    return saida


def salvar_sequencia(sinal, pessoa, sessao, condicao, mao, largura, altura,
                     tempos, pontos, pasta=config.PASTA_SEQUENCIAS):
    """Salva uma sequência em um arquivo próprio (.npz).

    Por quê um arquivo por sequência: para apagar uma gravação ruim basta
    apagar o arquivo.
    """
    pasta_sinal = Path(pasta) / sinal
    pasta_sinal.mkdir(parents=True, exist_ok=True)
    numero = 1
    while (pasta_sinal / f"{pessoa}__{sessao}__{numero:03d}.npz").exists():
        numero += 1
    caminho = pasta_sinal / f"{pessoa}__{sessao}__{numero:03d}.npz"
    tempos = np.asarray(tempos, dtype=np.float64)
    np.savez_compressed(
        caminho,
        tempos=tempos - tempos[0],
        pontos=np.asarray(pontos, dtype=np.float64),   # crus, como nas letras paradas
        largura=largura, altura=altura, mao=mao,
        sinal=sinal, pessoa=pessoa, sessao=sessao, condicao=condicao,
    )
    return caminho


def contar_sequencias(pasta=config.PASTA_SEQUENCIAS):
    """sinal -> quantas sequências gravadas."""
    pasta = Path(pasta)
    if not pasta.exists():
        return Counter()
    return Counter(caminho.parent.name for caminho in pasta.glob("*/*.npz"))


def carregar_sequencias(pasta=config.PASTA_SEQUENCIAS):
    """Lê todas as sequências. Devolve (X, y, pessoas) com X de forma (n, 30, 65)."""
    X, y, pessoas = [], [], []
    for caminho in sorted(Path(pasta).glob("*/*.npz")):
        with np.load(caminho, allow_pickle=False) as arquivo:
            features = features_da_sequencia(
                arquivo["tempos"], arquivo["pontos"],
                int(arquivo["largura"]), int(arquivo["altura"]), str(arquivo["mao"]),
            )
            if features is None:
                continue
            X.append(features)
            y.append(str(arquivo["sinal"]))
            pessoas.append(str(arquivo["pessoa"]))
    if not X:
        return np.empty((0, N_PASSOS, N_FEATURES_PASSO), dtype=np.float32), np.array([]), np.array([])
    return np.stack(X), np.array(y), np.array(pessoas)


class ReconhecedorMovimento:
    """Observa a mão em tempo real e avisa quando vê um sinal com movimento.

    Regra: espera a mão PARAR e só então pergunta à rede "que gesto foi esse?".
    Por quê: no meio do caminho um Z ainda incompleto pode parecer outro
    sinal. Decidir só quando o gesto termina evita respostas apressadas.
    """

    def __init__(self, caminho_modelo=config.ARQUIVO_MODELO_MOVIMENTO,
                 confianca=0.8, intervalo=0.05, movimento_minimo=0.4, limite_parado=0.2):
        # Importado só aqui: quem usa apenas as letras paradas não precisa
        # ter o PyTorch instalado.
        from . import rede_movimento
        self._rede_movimento = rede_movimento
        self._rede, self.classes, self._media, self._desvio = rede_movimento.carregar_rede(caminho_modelo)
        self.confianca = confianca                # certeza mínima da rede (0 a 1)
        self.intervalo = intervalo                # segundos entre checagens
        self.movimento_minimo = movimento_minimo  # gesto menor que isso é só tremida
        self.limite_parado = limite_parado        # abaixo disso a mão "parou"
        self.reiniciar()

    def reiniciar(self):
        self._buffer = deque()     # (instante, pontos, lado, largura, altura)
        self._proxima_checagem = 0.0
        self._em_movimento = False

    def atualizar(self, mao, agora, lado=None):
        """Informe a mão do frame (ou None). Devolve o sinal aceito ou None."""
        if mao is None:
            # Em movimentos rápidos o MediaPipe perde a mão por 1 ou 2 frames;
            # isso é tolerado. Sumiço longo = o gesto acabou.
            if self._buffer and agora - self._buffer[-1][0] > 0.3:
                self.reiniciar()
            return None

        self._buffer.append((agora, mao.pontos, lado or mao.lado, mao.largura, mao.altura))
        while self._buffer[0][0] < agora - DURACAO:
            self._buffer.popleft()

        # Checar em todo frame seria desperdício: frames vizinhos dão quase a
        # mesma janela.
        if agora < self._proxima_checagem:
            return None
        self._proxima_checagem = agora + self.intervalo

        tempos = [item[0] for item in self._buffer]
        if len(tempos) < MINIMO_FRAMES or tempos[-1] - tempos[0] < 0.5:
            return None  # ainda vimos a mão por pouco tempo

        lado_comum = Counter(item[2] for item in self._buffer).most_common(1)[0][0]
        features = features_da_sequencia(
            tempos, np.stack([item[1] for item in self._buffer]),
            self._buffer[-1][3], self._buffer[-1][4], lado_comum,
        )
        if features is None:
            return None

        # 1) A mão ainda está se mexendo: o gesto não terminou. Só anota.
        if movimento_medio(features[-PASSOS_PARADA:]) >= self.limite_parado:
            self._em_movimento = True
            return None

        # 2) A mão está parada. Só interessa o momento em que ela ACABOU de
        #    parar; se já estava parada, não há gesto novo para julgar.
        if not self._em_movimento:
            return None
        self._em_movimento = False

        # 3) Foi só uma tremida? Então nem pergunta para a rede.
        if amplitude_do_movimento(features) < self.movimento_minimo:
            return None

        probabilidades = self._rede_movimento.prever_proba(
            self._rede, self._media, self._desvio, features[None])[0]
        melhor = int(np.argmax(probabilidades))
        sinal = self.classes[melhor]
        if sinal == CLASSE_NADA or probabilidades[melhor] < self.confianca:
            return None
        self.reiniciar()  # esvazia a janela: o mesmo gesto não é julgado duas vezes
        return sinal
