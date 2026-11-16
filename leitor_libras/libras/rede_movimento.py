"""Fase 2 — a rede GRU dos sinais com movimento (precisa do PyTorch).

Por quê GRU: ela lê a janela passo a passo e guarda um "resumo" do que já
viu, então consegue diferenciar trajetórias. Tem menos pesos que uma LSTM,
o que ajuda quando há poucos exemplos.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .sequencias import VERSAO_SEQUENCIAS, deslocar_no_tempo


class RedeGRU(nn.Module):
    def __init__(self, n_features, n_classes, oculto=64):
        super().__init__()
        self.gru = nn.GRU(n_features, oculto, batch_first=True)
        self.saida = nn.Linear(oculto, n_classes)

    def forward(self, x):
        # x: (lote, 30 passos, 65 features). Usamos só o estado final da GRU:
        # ele resume a janela inteira.
        _, estado = self.gru(x)
        return self.saida(estado[-1])


def treinar_rede(X, y_indices, n_classes, epocas=80, oculto=64, semente=42,
                 deslocamento_maximo=4):
    """Treina a GRU. Devolve (rede, media, desvio).

    X: (n, 30, 65); y_indices: (n,) inteiros de 0 a n_classes-1.
    deslocamento_maximo: quantos passos o gesto pode ser adiantado/atrasado
    nas cópias de treino (4 passos = 0,2 s).
    """
    torch.manual_seed(semente)
    gerador = np.random.default_rng(semente)

    # Coloca todas as features na mesma escala (a velocidade é bem menor que
    # as coordenadas). A média e o desvio ficam guardados com o modelo para
    # repetir a mesma conta no tempo real.
    plano = X.reshape(-1, X.shape[-1])
    media = plano.mean(axis=0)
    desvio = plano.std(axis=0)
    desvio = np.where(desvio < 1e-6, 1.0, desvio)  # colunas constantes (ex.: pulso = 0)

    alvos = torch.from_numpy(np.asarray(y_indices, dtype=np.int64))

    # Classes com menos exemplos pesam mais no erro, para não serem ignoradas.
    contagem = np.bincount(y_indices, minlength=n_classes).astype(np.float64)
    pesos = torch.tensor(contagem.sum() / (n_classes * np.maximum(contagem, 1)), dtype=torch.float32)

    rede = RedeGRU(X.shape[-1], n_classes, oculto)
    otimizador = torch.optim.Adam(rede.parameters(), lr=2e-3, weight_decay=1e-4)
    perda = nn.CrossEntropyLoss(weight=pesos)

    rede.train()
    tamanho_lote = 32
    for _ in range(epocas):
        ordem = gerador.permutation(len(X))
        for inicio in range(0, len(ordem), tamanho_lote):
            indices = ordem[inicio:inicio + tamanho_lote]
            # Cada exemplo entra um pouco adiantado ou atrasado (até ~0,2 s):
            # no tempo real o gesto nunca cai no mesmo ponto da janela.
            lote = np.stack([
                deslocar_no_tempo(X[i], int(gerador.integers(-deslocamento_maximo, deslocamento_maximo + 1)))
                for i in indices
            ])
            x = torch.from_numpy(((lote - media) / desvio).astype(np.float32))
            # Ruído leve a cada passada: com poucos exemplos a rede decora
            # fácil; o ruído obriga a aprender o gesto, não os números exatos.
            x = x + 0.05 * torch.randn_like(x)
            otimizador.zero_grad()
            perda(rede(x), alvos[torch.from_numpy(indices)]).backward()
            otimizador.step()
    rede.eval()
    return rede, media.astype(np.float32), desvio.astype(np.float32)


def prever_proba(rede, media, desvio, X):
    """Probabilidade de cada classe para cada sequência de X (n, 30, 65)."""
    rede.eval()
    with torch.no_grad():
        entrada = torch.from_numpy(((np.asarray(X) - media) / desvio).astype(np.float32))
        return torch.softmax(rede(entrada), dim=1).numpy()


def salvar_rede(caminho, rede, classes, media, desvio, info=None):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "estado": rede.state_dict(),
        "classes": list(classes),
        "media": torch.from_numpy(np.asarray(media, dtype=np.float32)),
        "desvio": torch.from_numpy(np.asarray(desvio, dtype=np.float32)),
        "n_features": rede.gru.input_size,
        "oculto": rede.gru.hidden_size,
        "versao": VERSAO_SEQUENCIAS,
        "info": info or {},
    }, caminho)


def carregar_rede(caminho):
    """Devolve (rede, classes, media, desvio)."""
    caminho = Path(caminho)
    if not caminho.exists():
        raise SystemExit(f"Modelo de movimento não encontrado em {caminho}. Rode treinar_movimento.py.")
    # weights_only=True: o arquivo só pode conter números e textos, nunca
    # código. É a forma segura de abrir modelos do PyTorch.
    pacote = torch.load(caminho, map_location="cpu", weights_only=True)
    if pacote.get("versao") != VERSAO_SEQUENCIAS:
        raise SystemExit(f"O modelo {caminho} é de outra versão. Rode treinar_movimento.py de novo.")
    rede = RedeGRU(pacote["n_features"], len(pacote["classes"]), pacote["oculto"])
    rede.load_state_dict(pacote["estado"])
    rede.eval()
    return rede, pacote["classes"], pacote["media"].numpy(), pacote["desvio"].numpy()
