"""Mede, sem câmera, se o motor de linguagem AJUDA ou ATRAPALHA o reconhecimento.

Uso:
    python avaliar_linguagem.py
    python avaliar_linguagem.py --palavras 500 --repeticoes 5 --temperaturas 1,2,3

Como funciona
-------------
1. Treina o classificador com validação cruzada e guarda, para CADA amostra do
   CSV, a probabilidade que o modelo deu quando ela ficou de fora do treino.
2. "Digita" palavras: para cada letra sorteia amostras reais dessa letra (com
   as probabilidades guardadas) e decide a letra de duas formas:
     - só a câmera (argmax);
     - câmera + motor de linguagem, com cada combinação de parâmetros.
   As duas formas veem exatamente as mesmas amostras (comparação pareada).
3. Usa a mesma regra do reconhecer.py: a letra só entra se a confiança passa
   de CONFIANCA_MINIMA (e, com o motor, se a câmera apoia a escolha). Se não
   passa, o usuário "segura de novo": sorteia-se outra amostra, até 3 vezes.
4. Três tipos de texto:
   - palavras comuns do português (só com as letras que o modelo conhece);
   - fora do dicionário (nomes, siglas): é aqui que o motor pode ATRAPALHAR;
   - frases de 2 palavras (testa o bigrama).
5. A "temperatura" achata as probabilidades da câmera (T=1 = como saiu do
   modelo; T=2 e T=3 = câmera cada vez mais em dúvida, como numa luz ruim).

Limites (leia antes de confiar nos números)
--------------------------------------------
- Se o CSV tem uma pessoa só, a validação separa blocos de amostras vizinhas,
  não pessoas: a câmera parece melhor do que será com gente nova. Os valores
  absolutos são otimistas; a COMPARAÇÃO entre configurações vale mais.
- Só existem no CSV as letras que foram gravadas; as palavras testadas usam
  apenas essas letras.
- Não mede o estabilizador de 1 segundo nem J/Z.
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from libras import config, dados
from libras.linguagem import ModeloLinguagem, MotorLinguagem
from libras.modelo import criar_classificador

TENTATIVAS = 3   # quantas vezes o usuário "segura de novo" antes de desistir da letra


def ler_argumentos():
    p = argparse.ArgumentParser(description="Compara reconhecimento com e sem o motor de linguagem.")
    p.add_argument("--dados", type=Path, default=config.ARQUIVO_AMOSTRAS)
    p.add_argument("--linguagem", type=Path, default=config.ARQUIVO_LINGUAGEM)
    p.add_argument("--palavras", type=int, default=300, help="itens por categoria (padrão: 300)")
    p.add_argument("--repeticoes", type=int, default=3, help="sorteios de amostras por item (padrão: 3)")
    p.add_argument("--temperaturas", default="1,2,3", help="achatamento da câmera (padrão: 1,2,3)")
    p.add_argument("--bloco", type=int, default=40,
                   help="com uma pessoa só, amostras vizinhas em blocos deste tamanho ficam juntas")
    p.add_argument("--semente", type=int, default=7)
    p.add_argument("--saida", type=Path, default=config.PASTA_RELATORIOS / "avaliar_linguagem.json")
    return p.parse_args()


# ---------------------------------------------------------------------------
# 1) probabilidades da câmera, sempre com a amostra FORA do treino
# ---------------------------------------------------------------------------
def probabilidades_fora_do_treino(X, y, grupos, semente):
    classes = sorted(set(y.tolist()))
    coluna = {c: i for i, c in enumerate(classes)}
    P = np.zeros((len(y), len(classes)))
    n_folds = min(5, len(set(grupos.tolist())))
    for treino, teste in GroupKFold(n_splits=n_folds).split(X, y, grupos):
        modelo = criar_classificador("rf", semente)
        modelo.fit(X[treino], y[treino])
        prob = modelo.predict_proba(X[teste])
        for j, c in enumerate(modelo.classes_):
            P[teste, coluna[str(c)]] = prob[:, j]
    return classes, P


def achatar(P, temperatura):
    if temperatura == 1:
        return P
    Q = np.power(np.clip(P, 1e-12, 1.0), 1.0 / temperatura)
    return Q / Q.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# 2) os textos que serão "digitados"
# ---------------------------------------------------------------------------
def sortear_itens(lm, classes, n, rng):
    """Devolve {categoria: [texto, ...]} só com letras que o modelo conhece."""
    conhecidas = {c.lower() for c in classes}
    elegiveis = [i for i, w in enumerate(lm.norm)
                 if 3 <= len(w) <= 8 and set(w) <= conhecidas]
    itens = {}
    if elegiveis:
        pesos = lm.cont[elegiveis] / lm.cont[elegiveis].sum()
        escolhidos = rng.choice(elegiveis, size=min(n, len(elegiveis)), replace=False, p=pesos)
        itens["palavras_comuns"] = [lm.norm[i].upper() for i in escolhidos]

    letras = sorted(conhecidas)
    fora = set()
    while len(fora) < n and letras:
        palavra = "".join(rng.choice(letras, size=int(rng.integers(4, 7))))
        if palavra not in lm.indice:
            fora.add(palavra)
        if len(fora) >= n or len(letras) < 2:
            break
    itens["fora_do_dicionario"] = sorted(p.upper() for p in fora)

    elegivel_set = set(elegiveis)
    pares = []
    for a, (seguintes, probs) in lm.bi.items():
        if a in elegivel_set:
            for b, p in zip(seguintes, probs):
                if int(b) in elegivel_set:
                    pares.append((lm.norm[a].upper() + " " + lm.norm[int(b)].upper(), lm.cont[a] * p))
    if pares:
        pares.sort(key=lambda x: -x[1])
        itens["frases_2_palavras"] = [t for t, _ in pares[:n]]
    return itens


# ---------------------------------------------------------------------------
# 3) a simulação
# ---------------------------------------------------------------------------
def montar_sorteios(textos, linhas_por_letra, repeticoes, rng):
    """Para cada (texto, repetição, posição): TENTATIVAS linhas de P sorteadas
    com a letra certa. Fixo para todas as configurações (comparação pareada)."""
    sorteios = {}
    for texto in textos:
        for r in range(repeticoes):
            sorteios[(texto, r)] = [
                rng.choice(linhas_por_letra[c], size=TENTATIVAS) if c != " " else None
                for c in texto
            ]
    return sorteios


def digitar(texto, sorteio, P, classes, motor):
    """Digita um texto. Devolve (texto_final, erros_aceitos, tentativas_gastas).

    motor=None: só a câmera. Em ambos, a letra entra se a confiança passa de
    CONFIANCA_MINIMA; senão o usuário segura de novo (próxima linha sorteada).
    """
    saida = ""
    erros = tentativas = 0
    for certa, linhas in zip(texto, sorteio):
        if certa == " ":
            saida += " "
            continue
        escolhida = "?"
        for linha in linhas:
            tentativas += 1
            p = P[linha]
            if motor is None:
                i = int(np.argmax(p))
                letra, confianca, apoiada = classes[i], float(p[i]), True
            else:
                letra, confianca, _, apoiada = motor.ajustar(p, saida)
            if apoiada and confianca >= config.CONFIANCA_MINIMA:
                escolhida = letra
                break
        saida += escolhida
        if escolhida != certa and escolhida != "?":
            erros += 1
    return saida, erros, tentativas


def configuracoes():
    """(nome, penalidade, bonus_max, piso_camera, lambda_bigrama) — None = sem motor."""
    d = (config.PENALIDADE_INVALIDA, config.BONUS_MAX, config.PISO_CAMERA, config.LAMBDA_BIGRAMA)
    return [
        ("sem_idioma", None),
        ("padrao", d),
        ("so_penalidade", (d[0], 0.0, d[2], d[3])),
        ("so_bonus", (1.0, d[1], d[2], d[3])),
        ("penalidade_0.5", (0.5, d[1], d[2], d[3])),
        ("penalidade_0.1", (0.1, d[1], d[2], d[3])),
        ("penalidade_0.05", (0.05, d[1], d[2], d[3])),
        ("bonus_2.0", (d[0], 2.0, d[2], d[3])),
        ("piso_0", (d[0], d[1], 0.0, d[3])),
        ("piso_0.35", (d[0], d[1], 0.35, d[3])),
        ("bigrama_0", (d[0], d[1], d[2], 0.0)),
        ("bigrama_0.8", (d[0], d[1], d[2], 0.8)),
    ]


def avaliar(itens, sorteios, P, classes, lm, repeticoes):
    """{categoria: {nome_config: métricas}} para uma temperatura."""
    resultado = {}
    for categoria, textos in itens.items():
        resultado[categoria] = {}
        base = {}
        for nome, cfg in configuracoes():
            motor = None
            if cfg is not None:
                lm.penalidade, lm.bonus_max, piso, lm.lambda_bigrama = cfg
                motor = MotorLinguagem(lm, classes, piso_camera=piso)
            certas = erros = tentativas = letras = 0
            ajudou = prejudicou = 0
            for texto in textos:
                for r in range(repeticoes):
                    final, e, t = digitar(texto, sorteios[(texto, r)], P, classes, motor)
                    certa = final == texto
                    certas += certa
                    erros += e
                    tentativas += t
                    letras += sum(c != " " for c in texto)
                    if cfg is None:
                        base[(texto, r)] = certa
                    else:
                        ajudou += certa and not base[(texto, r)]
                        prejudicou += (not certa) and base[(texto, r)]
            n = len(textos) * repeticoes
            resultado[categoria][nome] = {
                "palavras_certas_pct": 100.0 * certas / n,
                "letras_erradas_aceitas_pct": 100.0 * erros / letras,
                "tentativas_por_letra": tentativas / letras,
                "ajudou": int(ajudou), "prejudicou": int(prejudicou), "n": n,
            }
    # devolve os parâmetros ao padrão
    lm.penalidade, lm.bonus_max, lm.lambda_bigrama = (
        config.PENALIDADE_INVALIDA, config.BONUS_MAX, config.LAMBDA_BIGRAMA)
    return resultado


def imprimir(resultado, temperatura):
    for categoria, por_config in resultado.items():
        print(f"\n=== {categoria} | temperatura da câmera = {temperatura} ===")
        print(f"{'configuração':<18}{'palavras certas':>16}{'letras erradas':>16}"
              f"{'tentativas/letra':>18}{'ajudou':>8}{'atrapalhou':>12}")
        for nome, m in por_config.items():
            print(f"{nome:<18}{m['palavras_certas_pct']:>15.1f}%{m['letras_erradas_aceitas_pct']:>15.2f}%"
                  f"{m['tentativas_por_letra']:>18.2f}{m['ajudou']:>8}{m['prejudicou']:>12}")


def main():
    args = ler_argumentos()
    t0 = time.monotonic()
    amostras = dados.carregar_amostras(args.dados)
    X, y, pessoas, _ = dados.montar_matriz(amostras)
    if len(y) == 0:
        raise SystemExit("Sem amostras. Grave ou importe dados primeiro.")
    if not args.linguagem.exists():
        raise SystemExit(f"{args.linguagem} não existe. Rode gerar_modelo_linguagem.py.")

    n_pessoas = len(set(pessoas.tolist()))
    if n_pessoas >= 2:
        grupos, modo = pessoas, f"{n_pessoas} pessoas (cada pessoa fica fora do treino)"
    else:
        # Uma pessoa só: blocos de amostras vizinhas ficam juntos. Menos
        # otimista do que embaralhar, mas ainda otimista.
        contador = defaultdict(int)
        grupos = []
        for letra in y:
            grupos.append(f"{letra}-{contador[letra] // args.bloco}")
            contador[letra] += 1
        grupos, modo = np.array(grupos), f"UMA pessoa só: blocos de {args.bloco} amostras (resultado OTIMISTA)"
    print(f"{len(y)} amostras, {len(set(y.tolist()))} letras | validação: {modo}")

    classes, P = probabilidades_fora_do_treino(X, y, grupos, args.semente)
    acuracia = float(np.mean(np.array(classes)[P.argmax(axis=1)] == y))
    print(f"Acurácia da câmera sozinha (amostra a amostra, fora do treino): {acuracia:.1%}")

    lm = ModeloLinguagem(args.linguagem)
    rng = np.random.default_rng(args.semente)
    itens = sortear_itens(lm, classes, args.palavras, rng)
    print("Itens:", {k: len(v) for k, v in itens.items()}, "| letras:", "".join(classes))
    linhas_por_letra = {c: np.where(y == c)[0] for c in classes}
    textos = sorted({t for v in itens.values() for t in v})
    sorteios = montar_sorteios(textos, linhas_por_letra, args.repeticoes, rng)

    saida = {"amostras": int(len(y)), "validacao": modo, "acuracia_camera": acuracia,
             "classes": classes, "confianca_minima": config.CONFIANCA_MINIMA,
             "itens": {k: len(v) for k, v in itens.items()}, "por_temperatura": {}}
    for texto_t in args.temperaturas.split(","):
        T = float(texto_t)
        # índice das linhas de P é o mesmo; só as probabilidades são achatadas
        resultado = avaliar(itens, sorteios, achatar(P, T), classes, lm, args.repeticoes)
        saida["por_temperatura"][texto_t] = resultado
        imprimir(resultado, texto_t)

    args.saida.parent.mkdir(parents=True, exist_ok=True)
    args.saida.write_text(json.dumps(saida, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nRelatório salvo em {args.saida}  ({time.monotonic() - t0:.0f} s)")


if __name__ == "__main__":
    main()
