"""Etapa 4 — o classificador das letras paradas.

Começamos simples de propósito: com 88 números por amostra e algumas
centenas de amostras por letra, uma Random Forest ou uma rede pequena treina
em segundos numa CPU comum e já resolve bem. Rede grande aqui só decoraria
as pessoas do treino.
"""

from datetime import datetime
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import N_FEATURES, VERSAO_FEATURES

TIPOS = ("rf", "mlp")


def criar_classificador(tipo="rf", semente=42):
    """Cria um classificador ainda não treinado.

    rf  = Random Forest: robusta, quase sem ajustes, boa primeira escolha.
    mlp = rede neural pequena: costuma generalizar um pouco melhor quando há
          dados de várias pessoas, mas é mais sensível a poucos dados.
    """
    if tipo == "rf":
        return RandomForestClassifier(
            # 100 árvores: medido neste projeto, cada predição leva ~17 ms.
            # Com 200 a acurácia quase não muda e o tempo real fica mais lento.
            n_estimators=100,
            class_weight="balanced",  # compensa letras com menos amostras
            n_jobs=-1,                # usa todos os núcleos no treino
            random_state=semente,     # mesma semente = mesmo resultado sempre
        )
    if tipo == "mlp":
        # A rede precisa das features na mesma escala; o StandardScaler faz
        # isso e fica guardado junto com o modelo (o "pipeline").
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3,
                          max_iter=1000, random_state=semente),
        )
    raise ValueError(f"Tipo de modelo desconhecido: {tipo!r} (use {TIPOS})")


def preparar_para_tempo_real(classificador):
    """Ajusta o modelo para prever UMA amostra por vez, rápido.

    Por quê: no treino a floresta usa vários núcleos (n_jobs=-1). Para uma
    amostra só, o custo de dividir o trabalho é maior que o trabalho em si,
    e cada predição ficaria várias vezes mais lenta.
    """
    if hasattr(classificador, "n_jobs"):
        classificador.n_jobs = 1
    return classificador


def salvar_modelo(caminho, classificador, info):
    """Salva o modelo treinado junto com as informações de como foi treinado."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    info = dict(info)
    info["versao_features"] = VERSAO_FEATURES
    info["n_features"] = N_FEATURES
    info["treinado_em"] = datetime.now().isoformat(timespec="seconds")
    joblib.dump({"classificador": classificador, "info": info}, caminho)


def carregar_modelo(caminho):
    """Carrega (classificador, info). Só abra arquivos que VOCÊ treinou:
    arquivos .joblib de origem desconhecida podem executar código."""
    caminho = Path(caminho)
    if not caminho.exists():
        raise SystemExit(
            f"Modelo não encontrado em {caminho}.\n"
            "Grave amostras (capturar.py) e treine (treinar.py) primeiro."
        )
    pacote = joblib.load(caminho)
    info = pacote["info"]
    if info.get("versao_features") != VERSAO_FEATURES:
        # Um modelo treinado com outra receita de features daria respostas
        # erradas sem avisar. Melhor parar e pedir um novo treino.
        raise SystemExit(
            f"O modelo {caminho} foi treinado com outra versão das features.\n"
            "Rode treinar.py de novo (os dados gravados continuam valendo)."
        )
    return pacote["classificador"], info
