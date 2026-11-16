"""Etapa 4 — treina o classificador das letras paradas.

Uso:
    python treinar.py                 # Random Forest (padrão), amostras locais
    python treinar.py --nuvem         # baixa o banco de amostras do GitHub e treina com ele
    python treinar.py --modelo mlp    # rede neural pequena
    python treinar.py --excluir-pessoas joao,bia   # guarda essas pessoas para o teste final

O treino leva segundos. Antes de salvar, o script mostra uma estimativa
honesta da acurácia (testando em pessoas que ficaram fora do treino).
"""

import argparse
from pathlib import Path

from libras import config
from libras.modelo import TIPOS
from libras.nuvem import obter_banco
from libras.treino import treinar_e_salvar


def ler_argumentos():
    p = argparse.ArgumentParser(description="Treina o classificador do alfabeto de Libras.")
    p.add_argument("--modelo", choices=TIPOS, default="rf",
                   help="rf = Random Forest (padrão), mlp = rede neural pequena")
    p.add_argument("--dados", type=Path, default=config.ARQUIVO_AMOSTRAS)
    p.add_argument("--nuvem", action="store_true",
                   help="baixa o banco de amostras do GitHub e usa ele no lugar de --dados")
    p.add_argument("--saida", type=Path, default=config.ARQUIVO_CLASSIFICADOR)
    p.add_argument("--excluir-pessoas", default="",
                   help="pessoas (separadas por vírgula) que ficam FORA do treino, "
                        "reservadas para o teste final com avaliar.py")
    return p.parse_args()


def main():
    args = ler_argumentos()
    caminho, info_extra = args.dados, None
    if args.nuvem:
        banco = obter_banco("nuvem")
        caminho = banco["caminho"]
        info_extra = {"origem_dados": banco["origem"], "assinatura_dados": banco["assinatura"]}
    treinar_e_salvar(caminho, args.saida, args.modelo,
                     excluir_pessoas=args.excluir_pessoas.split(","), info_extra=info_extra)
    print(f"Modelo salvo em {args.saida}")
    print("Próximo passo: python app.py   (ou python reconhecer.py)")


if __name__ == "__main__":
    main()
