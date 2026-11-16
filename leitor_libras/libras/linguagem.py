"""Motor de linguagem: ajuda a câmera a escolher entre letras parecidas.

A câmera sozinha confunde M/N, U/V, etc. O português ajuda: depois de "AM"
é bem mais provável vir "O" (AMOR) do que "Z". Este módulo combina as duas
informações com uma regra de Bayes simplificada:

    P(letra | câmera, contexto)  ∝  P_câmera(letra) × M(letra)

M é o peso de contexto e depende só do prefixo da palavra atual e da palavra
anterior (por isso é calculado quando o texto muda, não a cada frame):

- letra que continua alguma palavra: M de 1 até 1 + bonus_max, proporcional à
  probabilidade da letra no idioma;
- letra que não continua nenhuma palavra: M = penalidade (padrão 0.2).
  Nunca zero, para nomes próprios e siglas ainda poderem ser escritos se a
  câmera estiver bem confiante;
- prefixo fora do dicionário (nome próprio já em andamento): M = 1 em tudo;
- início de palavra: só bônus, nunca penalidade.

O modelo (lm_ptbr.json) vem de gerar_modelo_linguagem.py: frequências de
palavras e bigramas. Este arquivo não usa câmera nem relógio, então é testável
sem webcam.
"""

import json
import unicodedata
from bisect import bisect_left

import numpy as np

from . import config


def sem_acento(texto):
    return "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn")


def contexto_do_texto(texto):
    """(prefixo da palavra em andamento, palavra anterior) de um texto."""
    partes = texto.split(" ")
    anterior = next((p for p in reversed(partes[:-1]) if p), "")
    return partes[-1], anterior


class ModeloLinguagem:
    """Vocabulário ordenado (uma trie implícita: cada prefixo é uma faixa
    contígua, achada por bisect), soma acumulada de frequências e bigramas."""

    def __init__(self, caminho, penalidade=config.PENALIDADE_INVALIDA,
                 bonus_max=config.BONUS_MAX, lambda_bigrama=config.LAMBDA_BIGRAMA):
        self.penalidade = penalidade
        self.bonus_max = bonus_max
        self.lambda_bigrama = lambda_bigrama
        with open(caminho, "r", encoding="utf-8") as arquivo:
            dados = json.load(arquivo)
        self.norm = [v[0] for v in dados["v"]]   # sem acento, em ordem alfabética
        self.disp = [v[1] for v in dados["v"]]   # forma acentuada mais comum
        self.cont = np.array([v[2] for v in dados["v"]], dtype=np.float64)
        self.acum = np.concatenate(([0.0], np.cumsum(self.cont)))
        self.total = float(self.acum[-1])
        self.indice = {p: i for i, p in enumerate(self.norm)}
        self.bi = {}   # índice da palavra anterior -> (índices das seguintes, P(seguinte | anterior))
        for chave, plano in dados["b"].items():
            i = int(chave)
            self.bi[i] = (np.array(plano[0::2], dtype=np.int64),
                          np.minimum(np.array(plano[1::2], dtype=np.float64) / self.cont[i], 1.0))

    def faixa(self, prefixo):
        return bisect_left(self.norm, prefixo), bisect_left(self.norm, prefixo + "￿")

    def indice_palavra(self, palavra):
        return self.indice.get(sem_acento(palavra).lower()) if palavra else None

    def _massa_letras(self, prefixo, anterior):
        """Probabilidade, no idioma, das palavras que continuam `prefixo` com
        cada letra a-z (vetor de 26)."""
        massa = np.zeros(26)
        for k in range(26):
            lo, hi = self.faixa(prefixo + chr(97 + k))
            if hi > lo:
                massa[k] = (self.acum[hi] - self.acum[lo]) / self.total
        if anterior is not None and anterior in self.bi:
            indices, probs = self.bi[anterior]
            massa_bi = np.zeros(26)
            n = len(prefixo)
            for j, p in zip(indices, probs):
                palavra = self.norm[j]
                if len(palavra) > n and palavra.startswith(prefixo):
                    massa_bi[ord(palavra[n]) - 97] += p
            massa = (1 - self.lambda_bigrama) * massa + self.lambda_bigrama * massa_bi
        return massa

    def multiplicador(self, prefixo, anterior):
        """M(letra) para as 26 letras A-Z."""
        mult = np.ones(26)
        if prefixo:
            lo, hi = self.faixa(prefixo)
            if hi <= lo:        # prefixo fora do dicionário: sem opinião
                return mult
        massa = self._massa_letras(prefixo, anterior)
        maximo = massa.max()
        if maximo <= 0:
            return mult
        valida = massa > 0
        mult[valida] = 1.0 + self.bonus_max * (massa[valida] / maximo)
        if prefixo:             # no início da palavra só há bônus
            mult[~valida] = self.penalidade
        return mult

    def sugerir(self, prefixo, anterior, n=config.NUM_SUGESTOES):
        """Até n palavras (maiúsculas, acentuadas) mais prováveis."""
        candidatas, pbi = set(), {}
        if anterior is not None and anterior in self.bi:
            for j, p in zip(*self.bi[anterior]):
                palavra = self.norm[j]
                if palavra.startswith(prefixo) and len(palavra) > len(prefixo):
                    pbi[j] = p
                    candidatas.add(j)
        if prefixo:
            lo, hi = self.faixa(prefixo)
            if hi > lo:
                fatia = self.cont[lo:hi]
                k = min(30, hi - lo)
                for pos in np.argpartition(-fatia, k - 1)[:k]:
                    j = lo + int(pos)
                    if len(self.norm[j]) > len(prefixo):
                        candidatas.add(j)
        pontos = sorted(
            ((1 - self.lambda_bigrama) * self.cont[j] / self.total + self.lambda_bigrama * pbi.get(j, 0.0), j)
            for j in candidatas)
        return [self.disp[j].upper() for _, j in reversed(pontos[-n:])]


class MotorLinguagem:
    """Liga o ModeloLinguagem às classes do classificador.

    Guarda o último multiplicador calculado: o texto só muda quando uma letra
    entra, então por frame o custo é uma multiplicação de poucos números.
    """

    def __init__(self, modelo, classes, piso_camera=config.PISO_CAMERA):
        self.modelo = modelo
        self.classes = [str(c) for c in classes]
        self.piso_camera = piso_camera
        # posição (0-25) de cada classe no vetor A-Z; -1 para o que não é letra
        self._pos = np.array([ord(c) - 65 if len(c) == 1 and "A" <= c <= "Z" else -1
                              for c in self.classes])
        self._chave = None
        self._mult = np.ones(len(self.classes))
        self.sugestoes = []

    def atualizar_contexto(self, texto):
        """Recalcula pesos e sugestões se o texto mudou. Barato se não mudou."""
        prefixo, anterior = contexto_do_texto(texto)
        chave = (prefixo, anterior)
        if chave == self._chave:
            return
        self._chave = chave
        prefixo_norm = sem_acento(prefixo).lower()
        idx_anterior = self.modelo.indice_palavra(anterior)
        mult26 = self.modelo.multiplicador(prefixo_norm, idx_anterior)
        self._mult = np.where(self._pos >= 0, mult26[np.maximum(self._pos, 0)], 1.0)
        self.sugestoes = (self.modelo.sugerir(prefixo_norm, idx_anterior)
                          if (prefixo_norm or idx_anterior is not None) else [])

    def ajustar(self, probabilidades, texto):
        """Posterior da letra para o texto atual.

        Devolve (letra, confianca 0-1, letra_da_camera, apoiada):
        - apoiada = a câmera deu pelo menos `piso_camera` à letra escolhida.
          Sem isso o idioma não pode criar letra: quem manda é a câmera.
        """
        self.atualizar_contexto(texto)
        p = np.asarray(probabilidades, dtype=np.float64)
        melhor_camera = int(np.argmax(p))
        ajustado = p * self._mult
        soma = ajustado.sum()
        if soma <= 0:
            return self.classes[melhor_camera], float(p[melhor_camera]), self.classes[melhor_camera], True
        ajustado = ajustado / soma
        i = int(np.argmax(ajustado))
        return (self.classes[i], float(ajustado[i]), self.classes[melhor_camera],
                bool(p[i] >= self.piso_camera))
