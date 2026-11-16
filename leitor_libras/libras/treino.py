"""Etapa 4 — o passo a passo do treino, usado pelo treinar.py e pelo app.py.

Fica aqui (e não só no treinar.py) para o app poder treinar sozinho com o
banco de amostras da nuvem, do mesmo jeito que o script de linha de comando.
"""

from collections import Counter
from pathlib import Path

from . import config, dados
from .avaliacao import texto_do_relatorio, validar_deixando_um_grupo_de_fora
from .modelo import criar_classificador, salvar_modelo


def mostrar_contagens(y, pessoas, avisar=print):
    por_letra = Counter(y.tolist())
    por_pessoa = Counter(pessoas.tolist())
    avisar(f"\n{len(y)} amostras, {len(por_letra)} letras, {len(por_pessoa)} pessoa(s).")
    avisar("Por pessoa: " + ", ".join(f"{p} {n}" for p, n in sorted(por_pessoa.items())))
    avisar("Por letra:  " + " ".join(f"{letra}:{n}" for letra, n in sorted(por_letra.items())))
    poucas = [letra for letra, n in sorted(por_letra.items()) if n < config.META_AMOSTRAS]
    if poucas:
        avisar(f"Aviso: abaixo da meta de {config.META_AMOSTRAS} amostras: {', '.join(poucas)}")
    nao_gravadas = [letra for letra in config.LETRAS_ESTATICAS if letra not in por_letra]
    if nao_gravadas:
        avisar(f"Aviso: letras sem nenhuma amostra (o modelo nunca vai responder): "
               f"{', '.join(nao_gravadas)}")


def estimar_acuracia(X, y, pessoas, sessoes, tipo, avisar=print):
    """Mede a acurácia sem enganar a si mesmo. Devolve um resumo para guardar."""
    n_pessoas = len(set(pessoas.tolist()))
    n_sessoes = len(set(sessoes.tolist()))

    if n_pessoas >= 2:
        avisar("\nValidação: cada pessoa fica fora do treino uma vez.")
        resultado = validar_deixando_um_grupo_de_fora(X, y, pessoas, tipo)
        tipo_validacao = "pessoa_de_fora"
        if n_pessoas < 4:
            avisar("Aviso: com menos de 4 pessoas esse número oscila muito. "
                   "Grave mais pessoas para confiar nele.")
    elif n_sessoes >= 2:
        avisar("\nValidação: cada SESSÃO fica fora do treino uma vez.")
        avisar("Aviso: só há uma pessoa nos dados. Este número diz se o modelo funciona "
               "para ELA em outro dia; com gente nova a acurácia será menor.")
        resultado = validar_deixando_um_grupo_de_fora(X, y, sessoes, tipo)
        tipo_validacao = "sessao_de_fora"
    else:
        avisar("\nAviso: só há uma pessoa e uma sessão. Não dá para medir a acurácia de "
               "forma honesta (testar nos mesmos frames do treino daria ~100% falsos).")
        avisar("Grave outra sessão ou outra pessoa para ter uma estimativa.")
        return {"validacao": "nenhuma"}

    for grupo, (acertos, total) in resultado.por_grupo.items():
        avisar(f"  {grupo:<28} {acertos:>5}/{total:<5} {acertos / total:6.1%}")
    avisar(f"Média: {resultado.media_entre_grupos:.1%}")
    avisar(texto_do_relatorio(resultado.y_real, resultado.y_previsto))
    return {"validacao": tipo_validacao,
            "acuracia_validacao": resultado.media_entre_grupos,
            "acuracia_por_grupo": resultado.acuracia_por_grupo}


def treinar_e_salvar(caminho_dados, saida=config.ARQUIVO_CLASSIFICADOR, tipo="rf",
                     excluir_pessoas=(), info_extra=None, avisar=print):
    """Lê o CSV, mede a acurácia, treina com tudo e salva. Devolve o `info` salvo.

    `info_extra` entra no arquivo do modelo (o app guarda de onde vieram os
    dados e qual versão deles, para saber quando precisa treinar de novo).
    """
    amostras = dados.carregar_amostras(Path(caminho_dados))
    if not amostras:
        raise SystemExit(f"Nenhuma amostra em {caminho_dados}. Rode capturar.py primeiro.")

    excluidas = {dados.limpar_nome(nome) for nome in excluir_pessoas if nome.strip()}
    if excluidas:
        desconhecidas = excluidas - {a.pessoa for a in amostras}
        if desconhecidas:
            raise SystemExit(f"Pessoa(s) não encontrada(s) nos dados: {', '.join(sorted(desconhecidas))}")
        amostras = [a for a in amostras if a.pessoa not in excluidas]
        avisar(f"Fora do treino (reservadas para teste): {', '.join(sorted(excluidas))}")

    X, y, pessoas, sessoes = dados.montar_matriz(amostras)
    if len(set(y.tolist())) < 2:
        raise SystemExit("É preciso ter amostras de pelo menos 2 letras para treinar.")
    mostrar_contagens(y, pessoas, avisar)

    resumo = estimar_acuracia(X, y, pessoas, sessoes, tipo, avisar)

    # O modelo final usa TODOS os dados disponíveis: a validação acima já
    # respondeu "quão bom ele é"; agora queremos o melhor modelo possível.
    avisar(f"\nTreinando o modelo final ({tipo}) com {len(y)} amostras...")
    classificador = criar_classificador(tipo)
    classificador.fit(X, y)

    info = {
        "tipo": tipo,
        "classes": sorted(set(y.tolist())),
        # Guardamos quem estava no treino: o avaliar.py usa isso para recusar
        # um "teste" feito com as mesmas pessoas.
        "pessoas_treino": sorted(set(pessoas.tolist())),
        "n_amostras": int(len(y)),
        **resumo,
        **(info_extra or {}),
    }
    salvar_modelo(saida, classificador, info)
    return info
