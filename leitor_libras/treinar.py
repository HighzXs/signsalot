"""Etapa 4 — treina o classificador das letras paradas.

Uso:
    python treinar.py                 # Random Forest (padrão)
    python treinar.py --modelo mlp    # rede neural pequena
    python treinar.py --excluir-pessoas joao,bia   # guarda essas pessoas para o teste final

O treino leva segundos. Antes de salvar, o script mostra uma estimativa
honesta da acurácia (testando em pessoas que ficaram fora do treino).
"""

import argparse
from collections import Counter
from pathlib import Path

from libras import config, dados
from libras.avaliacao import texto_do_relatorio, validar_deixando_um_grupo_de_fora
from libras.modelo import TIPOS, criar_classificador, salvar_modelo


def ler_argumentos():
    p = argparse.ArgumentParser(description="Treina o classificador do alfabeto de Libras.")
    p.add_argument("--modelo", choices=TIPOS, default="rf",
                   help="rf = Random Forest (padrão), mlp = rede neural pequena")
    p.add_argument("--dados", type=Path, default=config.ARQUIVO_AMOSTRAS)
    p.add_argument("--saida", type=Path, default=config.ARQUIVO_CLASSIFICADOR)
    p.add_argument("--excluir-pessoas", default="",
                   help="pessoas (separadas por vírgula) que ficam FORA do treino, "
                        "reservadas para o teste final com avaliar.py")
    return p.parse_args()


def mostrar_contagens(y, pessoas):
    por_letra = Counter(y.tolist())
    por_pessoa = Counter(pessoas.tolist())
    print(f"\n{len(y)} amostras, {len(por_letra)} letras, {len(por_pessoa)} pessoa(s).")
    print("Por pessoa: " + ", ".join(f"{p} {n}" for p, n in sorted(por_pessoa.items())))
    print("Por letra:  " + " ".join(f"{letra}:{n}" for letra, n in sorted(por_letra.items())))
    poucas = [letra for letra, n in sorted(por_letra.items()) if n < config.META_AMOSTRAS]
    if poucas:
        print(f"Aviso: abaixo da meta de {config.META_AMOSTRAS} amostras: {', '.join(poucas)}")
    nao_gravadas = [letra for letra in config.LETRAS_ESTATICAS if letra not in por_letra]
    if nao_gravadas:
        print(f"Aviso: letras sem nenhuma amostra (o modelo nunca vai responder): "
              f"{', '.join(nao_gravadas)}")


def estimar_acuracia(X, y, pessoas, sessoes, tipo):
    """Mede a acurácia sem enganar a si mesmo. Devolve um resumo para guardar."""
    n_pessoas = len(set(pessoas.tolist()))
    n_sessoes = len(set(sessoes.tolist()))

    if n_pessoas >= 2:
        print("\nValidação: cada pessoa fica fora do treino uma vez.")
        resultado = validar_deixando_um_grupo_de_fora(X, y, pessoas, tipo)
        tipo_validacao = "pessoa_de_fora"
        if n_pessoas < 4:
            print("Aviso: com menos de 4 pessoas esse número oscila muito. "
                  "Grave mais pessoas para confiar nele.")
    elif n_sessoes >= 2:
        print("\nValidação: cada SESSÃO fica fora do treino uma vez.")
        print("Aviso: só há uma pessoa nos dados. Este número diz se o modelo funciona "
              "para ELA em outro dia; com gente nova a acurácia será menor.")
        resultado = validar_deixando_um_grupo_de_fora(X, y, sessoes, tipo)
        tipo_validacao = "sessao_de_fora"
    else:
        print("\nAviso: só há uma pessoa e uma sessão. Não dá para medir a acurácia de "
              "forma honesta (testar nos mesmos frames do treino daria ~100% falsos).")
        print("Grave outra sessão ou outra pessoa para ter uma estimativa.")
        return {"validacao": "nenhuma"}

    for grupo, (acertos, total) in resultado.por_grupo.items():
        print(f"  {grupo:<28} {acertos:>5}/{total:<5} {acertos / total:6.1%}")
    print(f"Média: {resultado.media_entre_grupos:.1%}")
    print(texto_do_relatorio(resultado.y_real, resultado.y_previsto))
    return {"validacao": tipo_validacao,
            "acuracia_validacao": resultado.media_entre_grupos,
            "acuracia_por_grupo": resultado.acuracia_por_grupo}


def main():
    args = ler_argumentos()
    amostras = dados.carregar_amostras(args.dados)
    if not amostras:
        raise SystemExit(f"Nenhuma amostra em {args.dados}. Rode capturar.py primeiro.")

    excluidas = {dados.limpar_nome(nome) for nome in args.excluir_pessoas.split(",") if nome.strip()}
    if excluidas:
        desconhecidas = excluidas - {a.pessoa for a in amostras}
        if desconhecidas:
            raise SystemExit(f"Pessoa(s) não encontrada(s) nos dados: {', '.join(sorted(desconhecidas))}")
        amostras = [a for a in amostras if a.pessoa not in excluidas]
        print(f"Fora do treino (reservadas para teste): {', '.join(sorted(excluidas))}")

    X, y, pessoas, sessoes = dados.montar_matriz(amostras)
    if len(set(y.tolist())) < 2:
        raise SystemExit("É preciso ter amostras de pelo menos 2 letras para treinar.")
    mostrar_contagens(y, pessoas)

    resumo = estimar_acuracia(X, y, pessoas, sessoes, args.modelo)

    # O modelo final usa TODOS os dados disponíveis: a validação acima já
    # respondeu "quão bom ele é"; agora queremos o melhor modelo possível.
    print(f"\nTreinando o modelo final ({args.modelo}) com {len(y)} amostras...")
    classificador = criar_classificador(args.modelo)
    classificador.fit(X, y)

    info = {
        "tipo": args.modelo,
        "classes": sorted(set(y.tolist())),
        # Guardamos quem estava no treino: o avaliar.py usa isso para recusar
        # um "teste" feito com as mesmas pessoas.
        "pessoas_treino": sorted(set(pessoas.tolist())),
        "n_amostras": int(len(y)),
        **resumo,
    }
    salvar_modelo(args.saida, classificador, info)
    print(f"Modelo salvo em {args.saida}")
    print("Próximo passo: python reconhecer.py")


if __name__ == "__main__":
    main()
