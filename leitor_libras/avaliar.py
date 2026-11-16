"""Etapa 6 — mede a acurácia com pessoas que NÃO estavam no treino.

Dois jeitos de usar:

1) Rodízio (recomendado enquanto há poucas pessoas):
       python avaliar.py
   Cada pessoa fica fora do treino uma vez; o modelo é treinado com as outras
   e testado só nela. Usa todos os dados sem nunca misturar treino e teste.

2) Teste final de um modelo já treinado:
       python treinar.py --excluir-pessoas joao,bia
       python avaliar.py --modelo modelos/alfabeto.joblib --pessoas-teste joao,bia
   O script se recusa a rodar se alguma pessoa do teste estava no treino.
"""

import argparse
from pathlib import Path

import numpy as np

from libras import config, dados
from libras.avaliacao import (salvar_matriz_confusao, texto_do_relatorio,
                              validar_deixando_um_grupo_de_fora)
from libras.modelo import TIPOS, carregar_modelo


def ler_argumentos():
    p = argparse.ArgumentParser(description="Avalia o modelo com pessoas fora do treino.")
    p.add_argument("--dados", type=Path, default=config.ARQUIVO_AMOSTRAS)
    p.add_argument("--tipo", choices=TIPOS, default="rf",
                   help="modelo usado no rodízio (padrão: rf)")
    p.add_argument("--modelo", type=Path, default=None,
                   help="avalia este modelo já treinado (exige --pessoas-teste)")
    p.add_argument("--pessoas-teste", default="",
                   help="pessoas, separadas por vírgula, que NÃO estavam no treino")
    p.add_argument("--saida", type=Path, default=config.PASTA_RELATORIOS / "confusao.csv",
                   help="onde salvar a matriz de confusão")
    return p.parse_args()


def rodizio_de_pessoas(amostras, tipo):
    X, y, pessoas, _ = dados.montar_matriz(amostras)
    n_pessoas = len(set(pessoas.tolist()))
    if n_pessoas < 2:
        raise SystemExit(
            "Só há uma pessoa nos dados. Para medir com quem não estava no treino é "
            "preciso gravar pelo menos mais uma pessoa (o ideal são 5 ou mais)."
        )
    print(f"Rodízio com {n_pessoas} pessoas: cada uma fica fora do treino uma vez.\n")
    resultado = validar_deixando_um_grupo_de_fora(X, y, pessoas, tipo)

    print(f"\n{'Pessoa (fora do treino)':<28} {'acertos':>11} {'acurácia':>9}")
    for pessoa, (acertos, total) in resultado.por_grupo.items():
        print(f"{pessoa:<28} {acertos:>5}/{total:<5} {acertos / total:>9.1%}")
    notas = resultado.acuracia_por_grupo
    pior = min(notas, key=notas.get)
    print(f"\nMédia entre pessoas: {resultado.media_entre_grupos:.1%}  "
          f"(pior: {pior} com {notas[pior]:.1%})")
    if n_pessoas < 4:
        print("Aviso: com menos de 4 pessoas essa média oscila muito. Trate como indício, "
              "não como resultado final.")
    return resultado.y_real, resultado.y_previsto


def teste_final(amostras, caminho_modelo, nomes_teste):
    classificador, info = carregar_modelo(caminho_modelo)
    pessoas_teste = {dados.limpar_nome(nome) for nome in nomes_teste.split(",") if nome.strip()}
    if not pessoas_teste:
        raise SystemExit("Com --modelo, diga quem testar: --pessoas-teste joao,bia")

    # A checagem mais importante deste arquivo: ninguém do teste pode ter
    # ajudado a treinar o modelo. Se ajudou, a acurácia sai inflada.
    vazamento = pessoas_teste & set(info.get("pessoas_treino", []))
    if vazamento:
        raise SystemExit(
            f"{', '.join(sorted(vazamento))} estava(m) no treino deste modelo.\n"
            "Treine de novo deixando essas pessoas de fora:\n"
            f"  python treinar.py --excluir-pessoas {','.join(sorted(pessoas_teste))}"
        )

    desconhecidas = pessoas_teste - {a.pessoa for a in amostras}
    if desconhecidas:
        raise SystemExit(f"Pessoa(s) sem amostras nos dados: {', '.join(sorted(desconhecidas))}")

    X, y, pessoas, _ = dados.montar_matriz([a for a in amostras if a.pessoa in pessoas_teste])
    previsto = classificador.predict(X)
    print(f"Modelo: {caminho_modelo}  (treinado com: {', '.join(info.get('pessoas_treino', []))})\n")
    for pessoa in sorted(pessoas_teste):
        dela = pessoas == pessoa
        acertos = int(np.sum(previsto[dela] == y[dela]))
        print(f"{pessoa:<28} {acertos:>5}/{int(np.sum(dela)):<5} {acertos / np.sum(dela):>9.1%}")
    print(f"\nAcurácia nas pessoas de teste: {np.mean(previsto == y):.1%}")
    return y, previsto


def main():
    args = ler_argumentos()
    amostras = dados.carregar_amostras(args.dados)
    if not amostras:
        raise SystemExit(f"Nenhuma amostra em {args.dados}. Rode capturar.py primeiro.")

    if args.modelo is not None:
        y_real, y_previsto = teste_final(amostras, args.modelo, args.pessoas_teste)
    else:
        if args.pessoas_teste:
            raise SystemExit("--pessoas-teste só faz sentido junto com --modelo.")
        y_real, y_previsto = rodizio_de_pessoas(amostras, args.tipo)

    print("\n" + texto_do_relatorio(y_real, y_previsto))
    caminho = salvar_matriz_confusao(y_real, y_previsto, args.saida)
    print(f"\nMatriz de confusão salva em {caminho}")


if __name__ == "__main__":
    main()
