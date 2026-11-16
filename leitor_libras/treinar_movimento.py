"""Fase 2 — treina a GRU dos sinais com movimento (J, Z, NADA).

Uso:
    pip install -r requirements-movimento.txt     # instala o PyTorch (uma vez)
    python treinar_movimento.py

Como nas letras paradas, a acurácia é medida deixando cada pessoa fora do
treino uma vez.
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from libras import config, sequencias


def ler_argumentos():
    p = argparse.ArgumentParser(description="Treina a rede dos sinais com movimento.")
    p.add_argument("--pasta", type=Path, default=config.PASTA_SEQUENCIAS)
    p.add_argument("--saida", type=Path, default=config.ARQUIVO_MODELO_MOVIMENTO)
    p.add_argument("--epocas", type=int, default=80)
    return p.parse_args()


def main():
    args = ler_argumentos()
    try:
        from libras import rede_movimento
    except ImportError:
        raise SystemExit("O PyTorch não está instalado. Rode:\n"
                         "  pip install -r requirements-movimento.txt")

    X, y, pessoas = sequencias.carregar_sequencias(args.pasta)
    if len(y) == 0:
        raise SystemExit(f"Nenhuma sequência em {args.pasta}. Rode capturar_movimento.py primeiro.")

    classes = sorted(set(y.tolist()))
    por_sinal = Counter(y.tolist())
    print(f"{len(y)} sequências | " + ", ".join(f"{s}: {n}" for s, n in sorted(por_sinal.items()))
          + f" | {len(set(pessoas.tolist()))} pessoa(s)")
    if len(classes) < 2:
        raise SystemExit("É preciso ter pelo menos 2 sinais gravados.")
    if sequencias.CLASSE_NADA not in classes:
        print(f"AVISO IMPORTANTE: não há sequências de {sequencias.CLASSE_NADA}. Sem elas a rede "
              "vai responder um sinal para QUALQUER movimento. Grave essa classe.")
    poucas = [s for s, n in por_sinal.items() if n < config.META_AMOSTRAS]
    if poucas:
        print(f"Aviso: abaixo da meta de {config.META_AMOSTRAS} sequências: {', '.join(sorted(poucas))}")

    indice_da_classe = {classe: i for i, classe in enumerate(classes)}
    y_indices = np.array([indice_da_classe[sinal] for sinal in y])

    # Validação honesta: cada pessoa fica fora do treino uma vez.
    nomes = sorted(set(pessoas.tolist()))
    resumo = {"validacao": "nenhuma"}
    if len(nomes) >= 2:
        print("\nValidação: cada pessoa fica fora do treino uma vez.")
        notas = {}
        for nome in nomes:
            teste = pessoas == nome
            rede, media, desvio = rede_movimento.treinar_rede(
                X[~teste], y_indices[~teste], len(classes), epocas=args.epocas)
            previsto = rede_movimento.prever_proba(rede, media, desvio, X[teste]).argmax(axis=1)
            notas[nome] = float(np.mean(previsto == y_indices[teste]))
            print(f"  {nome:<28} {int(np.sum(teste)):>5} sequências  {notas[nome]:6.1%}")
        media_notas = float(np.mean(list(notas.values())))
        print(f"Média entre pessoas: {media_notas:.1%}")
        resumo = {"validacao": "pessoa_de_fora", "acuracia_validacao": media_notas}
    else:
        print("\nAviso: só há uma pessoa. Não dá para medir a acurácia com gente nova; "
              "grave pelo menos mais uma pessoa.")

    print(f"\nTreinando a rede final com {len(y)} sequências...")
    rede, media, desvio = rede_movimento.treinar_rede(X, y_indices, len(classes), epocas=args.epocas)
    rede_movimento.salvar_rede(args.saida, rede, classes, media, desvio,
                               {"pessoas_treino": nomes, "n_sequencias": int(len(y)), **resumo})
    print(f"Modelo salvo em {args.saida}")
    print("O reconhecer.py passa a usar esse modelo automaticamente.")


if __name__ == "__main__":
    main()
