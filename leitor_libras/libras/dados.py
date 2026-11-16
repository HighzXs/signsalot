"""Etapa 2 — guardar e ler as amostras gravadas.

Decisão importante: o arquivo guarda os PONTOS CRUS do MediaPipe, não as
features prontas. Por quê: se amanhã a receita das features melhorar, basta
treinar de novo — ninguém precisa regravar nada.

Cada linha também diz QUEM gravou (pessoa) e em qual sessão. Sem isso é
impossível medir a acurácia com pessoas que não estavam no treino (etapa 6).
"""

import csv
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config
from .features import N_PONTOS, extrair_features

COLUNAS_META = ["letra", "pessoa", "sessao", "condicao", "mao", "largura", "altura", "momento"]
COLUNAS_PONTOS = [f"{eixo}{i}" for i in range(N_PONTOS) for eixo in "xyz"]
CABECALHO = COLUNAS_META + COLUNAS_PONTOS


@dataclass
class Amostra:
    """Um frame gravado: a letra, quem gravou e os 21 pontos da mão."""

    letra: str
    pessoa: str
    sessao: str
    condicao: str        # texto livre: "luz_forte_perto", "contra_luz", ...
    mao: str             # "direita" ou "esquerda"
    largura: int         # tamanho do frame (precisamos dele para normalizar)
    altura: int
    momento: str         # data e hora da gravação
    pontos: np.ndarray   # (21, 3) como o MediaPipe devolveu


def limpar_nome(texto, padrao="desconhecido"):
    """Padroniza nomes: "Ana Lúcia " e "ana_lucia" viram a mesma pessoa.

    Por quê: a avaliação agrupa as amostras pelo nome. Se a mesma pessoa
    aparecer com dois nomes, ela cai no treino E no teste, e a nota mente.
    """
    texto = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode("ascii")
    texto = re.sub(r"[^a-z0-9]+", "_", texto.strip().lower()).strip("_")
    return texto or padrao


def _conferir_cabecalho(caminho):
    with open(caminho, newline="", encoding="utf-8") as arquivo:
        cabecalho = next(csv.reader(arquivo), None)
    if cabecalho != CABECALHO:
        # Nunca apagamos nem "consertamos" dados sozinhos: quem decide é você.
        raise SystemExit(
            f"O arquivo {caminho} não está no formato esperado.\n"
            "Mova ou renomeie esse arquivo e rode de novo (nada foi alterado)."
        )


def salvar_amostras(amostras, caminho=config.ARQUIVO_AMOSTRAS):
    """Acrescenta amostras no fim do CSV (cria o arquivo se não existir)."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    novo = not caminho.exists() or caminho.stat().st_size == 0
    if not novo:
        _conferir_cabecalho(caminho)
    with open(caminho, "a", newline="", encoding="utf-8") as arquivo:
        escritor = csv.writer(arquivo)
        if novo:
            escritor.writerow(CABECALHO)
        for a in amostras:
            pontos = np.asarray(a.pontos, dtype=np.float64).reshape(N_PONTOS * 3)
            escritor.writerow(
                [a.letra, a.pessoa, a.sessao, a.condicao, a.mao, a.largura, a.altura, a.momento]
                + [f"{valor:.6f}" for valor in pontos]
            )


def carregar_amostras(caminho=config.ARQUIVO_AMOSTRAS):
    """Lê o CSV inteiro e devolve uma lista de Amostra."""
    caminho = Path(caminho)
    if not caminho.exists() or caminho.stat().st_size == 0:
        return []
    _conferir_cabecalho(caminho)
    amostras, ruins = [], 0
    with open(caminho, newline="", encoding="utf-8") as arquivo:
        leitor = csv.reader(arquivo)
        next(leitor)  # pula o cabeçalho
        for linha in leitor:
            if not linha:
                continue
            try:
                if len(linha) != len(CABECALHO):
                    raise ValueError("número de colunas errado")
                pontos = np.array(linha[len(COLUNAS_META):], dtype=np.float64).reshape(N_PONTOS, 3)
                if not np.all(np.isfinite(pontos)):
                    raise ValueError("ponto inválido")
                amostras.append(Amostra(
                    letra=linha[0], pessoa=linha[1], sessao=linha[2], condicao=linha[3],
                    mao=linha[4], largura=int(linha[5]), altura=int(linha[6]),
                    momento=linha[7], pontos=pontos,
                ))
            except ValueError:
                ruins += 1  # linha cortada (ex.: programa fechado no meio da escrita)
    if ruins:
        print(f"Aviso: {ruins} linha(s) com defeito foram ignoradas em {caminho}.")
    return amostras


def remover_ultimas(quantidade, caminho=config.ARQUIVO_AMOSTRAS):
    """Apaga as últimas N amostras (usado para desfazer uma rajada ruim)."""
    caminho = Path(caminho)
    if quantidade <= 0 or not caminho.exists():
        return 0
    with open(caminho, newline="", encoding="utf-8") as arquivo:
        linhas = [linha for linha in csv.reader(arquivo) if linha]
    if len(linhas) <= 1:
        return 0
    removidas = min(quantidade, len(linhas) - 1)  # o cabeçalho nunca sai
    # Escreve num arquivo temporário e troca no final: se o programa cair no
    # meio, o arquivo original continua inteiro.
    temporario = caminho.with_suffix(".tmp")
    with open(temporario, "w", newline="", encoding="utf-8") as arquivo:
        csv.writer(arquivo).writerows(linhas[: len(linhas) - removidas])
    os.replace(temporario, caminho)
    return removidas


def montar_matriz(amostras):
    """Transforma as amostras nas tabelas que o scikit-learn espera.

    Devolve (X, y, pessoas, sessoes):
      X        (n, 88) features;
      y        (n,)    letra de cada linha;
      pessoas  (n,)    quem gravou — usado para separar treino e teste;
      sessoes  (n,)    "pessoa/sessão" — plano B quando só há uma pessoa.
    """
    X, y, pessoas, sessoes = [], [], [], []
    for a in amostras:
        features = extrair_features(a.pontos, a.largura, a.altura, a.mao)
        if features is None:
            continue  # detecção quebrada: melhor descartar do que ensinar errado
        X.append(features)
        y.append(a.letra)
        pessoas.append(a.pessoa)
        sessoes.append(f"{a.pessoa}/{a.sessao}")
    if not X:
        return np.empty((0, 0), dtype=np.float32), np.array([]), np.array([]), np.array([])
    return np.vstack(X), np.array(y), np.array(pessoas), np.array(sessoes)
