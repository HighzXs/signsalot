"""Etapa 6 — medir a acurácia do jeito honesto.

Armadilha clássica: embaralhar todos os frames e separar 80% / 20%. Frames
vizinhos da mesma gravação são quase idênticos, então o "teste" vira cópia do
treino e a acurácia passa de 98% sem o modelo funcionar com gente nova.

O jeito certo: a pessoa inteira fica fora do treino. Fazemos isso uma vez
para cada pessoa ("leave-one-person-out") e olhamos a média.
"""

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .modelo import criar_classificador


@dataclass
class ResultadoValidacao:
    por_grupo: dict          # nome do grupo -> (acertos, total)
    y_real: np.ndarray       # letra correta de cada amostra testada
    y_previsto: np.ndarray   # letra que o modelo respondeu

    @property
    def acuracia_por_grupo(self):
        return {grupo: acertos / total for grupo, (acertos, total) in self.por_grupo.items()}

    @property
    def media_entre_grupos(self):
        """Média das notas das pessoas: cada pessoa pesa igual, não importa
        quantas amostras gravou."""
        return float(np.mean(list(self.acuracia_por_grupo.values())))


def validar_deixando_um_grupo_de_fora(X, y, grupos, tipo="rf", avisar=print):
    """Para cada grupo (pessoa): treina SEM ele e testa SÓ nele."""
    grupos = np.asarray(grupos)
    nomes = sorted(set(grupos.tolist()))
    if len(nomes) < 2:
        raise ValueError("São necessários pelo menos 2 grupos para validar.")

    por_grupo, reais, previstos = {}, [], []
    for nome in nomes:
        teste = grupos == nome
        treino = ~teste
        if len(set(y[treino].tolist())) < 2:
            avisar(f"  (pulei {nome}: sem ele sobra menos de 2 letras no treino)")
            continue
        nunca_vistas = sorted(set(y[teste].tolist()) - set(y[treino].tolist()))
        if nunca_vistas:
            avisar(f"  Aviso: só {nome} gravou {', '.join(nunca_vistas)}; "
                   "essas letras contam como erro nesta rodada.")
        classificador = criar_classificador(tipo)
        classificador.fit(X[treino], y[treino])
        previsto = classificador.predict(X[teste])
        por_grupo[nome] = (int(np.sum(previsto == y[teste])), int(np.sum(teste)))
        reais.append(y[teste])
        previstos.append(previsto)

    if not por_grupo:
        raise ValueError("Nenhum grupo pôde ser avaliado.")
    return ResultadoValidacao(por_grupo, np.concatenate(reais), np.concatenate(previstos))


def acuracia_por_letra(y_real, y_previsto):
    """letra -> (acertos, total). Mostra quais letras o modelo erra mais."""
    resultado = {}
    for letra in sorted(set(y_real.tolist())):
        da_letra = y_real == letra
        resultado[letra] = (int(np.sum(y_previsto[da_letra] == letra)), int(np.sum(da_letra)))
    return resultado


def confusoes_mais_comuns(y_real, y_previsto, quantas=10):
    """Lista (letra certa, letra respondida, vezes) dos erros mais frequentes."""
    erros = Counter((real, previsto) for real, previsto in zip(y_real.tolist(), y_previsto.tolist())
                    if real != previsto)
    return [(real, previsto, vezes) for (real, previsto), vezes in erros.most_common(quantas)]


def texto_do_relatorio(y_real, y_previsto):
    """Resumo legível: letras mais difíceis e trocas mais comuns."""
    linhas = []
    por_letra = acuracia_por_letra(y_real, y_previsto)
    piores = sorted(por_letra.items(), key=lambda item: item[1][0] / item[1][1])[:8]
    linhas.append("Letras mais difíceis (acertos/total):")
    linhas.append("  " + "  ".join(f"{letra} {a}/{t} ({a / t:.0%})" for letra, (a, t) in piores))
    confusoes = confusoes_mais_comuns(y_real, y_previsto)
    if confusoes:
        linhas.append("Trocas mais comuns (certa -> respondida):")
        linhas.append("  " + "  ".join(f"{r}->{p} {n}x" for r, p, n in confusoes))
    else:
        linhas.append("Nenhum erro.")
    return "\n".join(linhas)


def salvar_matriz_confusao(y_real, y_previsto, caminho):
    """Salva a matriz de confusão em CSV (abre no Excel).

    Linha = letra correta; coluna = letra que o modelo respondeu.
    """
    classes = sorted(set(y_real.tolist()) | set(y_previsto.tolist()))
    posicao = {letra: i for i, letra in enumerate(classes)}
    matriz = np.zeros((len(classes), len(classes)), dtype=int)
    for real, previsto in zip(y_real.tolist(), y_previsto.tolist()):
        matriz[posicao[real], posicao[previsto]] += 1
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.writer(arquivo)
        escritor.writerow(["certa \\ respondida"] + classes)
        for letra, linha in zip(classes, matriz):
            escritor.writerow([letra] + linha.tolist())
    return caminho
