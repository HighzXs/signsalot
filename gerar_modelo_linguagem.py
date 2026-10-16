"""Gera o lm_ptbr.json (unigramas + bigramas de palavras) usado pelo Modo Escritor.

Roda uma vez, offline. Exemplo:

    python gerar_modelo_linguagem.py --tatoeba por_sentences.tsv.bz2 --opensubs pt_br.txt.gz

Entradas aceitas (qualquer combinação):
  --tatoeba   export de frases do Tatoeba (id <TAB> idioma <TAB> texto), .tsv ou .bz2
  --opensubs  texto puro, uma frase por linha (OPUS OpenSubtitles pt_br), .txt ou .gz
              (um .gz truncado é lido até onde der)

Todas as palavras são normalizadas (minúsculas, sem acento) porque o Escritor
só enxerga letras A-Z. A forma acentuada mais frequente de cada palavra é
guardada à parte, para exibir/inserir "AMANHÃ" quando o usuário aceitar uma
sugestão.
"""
import argparse
import bz2
import gzip
import json
import re
import unicodedata
from collections import Counter, defaultdict

LETRAS_VALIDAS = set("abcdefghijklmnopqrstuvwxyzáàâãéêíóôõúüç")
TOKEN = re.compile(r"[^\W\d_]+", re.UNICODE)
VOGAIS = set("aeiouáàâãéêíóôõúü")
UMA_LETRA = {"a", "e", "o"}


def sem_acento(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def abrir(caminho):
    if caminho.endswith(".bz2"):
        return bz2.open(caminho, "rt", encoding="utf-8", errors="replace")
    if caminho.endswith(".gz"):
        return gzip.open(caminho, "rt", encoding="utf-8", errors="replace")
    return open(caminho, "r", encoding="utf-8", errors="replace")


def linhas(caminho, tatoeba):
    with abrir(caminho) as f:
        try:
            for linha in f:
                if tatoeba:
                    partes = linha.rstrip("\n").split("\t")
                    if len(partes) < 3:
                        continue
                    yield partes[2]
                else:
                    yield linha
        except EOFError:  # .gz baixado só em parte
            return


def token_valido(t):
    if len(t) == 1:
        return t in UMA_LETRA
    if not set(t) <= LETRAS_VALIDAS:
        return False
    if not (set(t) & VOGAIS):
        return False
    if re.search(r"(.)\1\1", t):
        return False
    return len(t) <= 24


def tokens_da_frase(frase):
    """Lista de tokens; None marca quebra (token inválido) para não ligar bigramas por cima dele."""
    saida = []
    for t in TOKEN.findall(frase.lower()):
        saida.append(t if token_valido(t) else None)
    return saida


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tatoeba")
    ap.add_argument("--opensubs")
    ap.add_argument("--peso-tatoeba", type=int, default=3,
                    help="peso das frases do Tatoeba (mais limpas que legendas)")
    ap.add_argument("--max-vocab", type=int, default=50000)
    ap.add_argument("--min-uni", type=int, default=5)
    ap.add_argument("--min-bi", type=int, default=3)
    ap.add_argument("--bi-por-palavra", type=int, default=15)
    ap.add_argument("--bi-palavras", type=int, default=15000,
                    help="só as N palavras mais frequentes ganham lista de bigramas")
    ap.add_argument("--saida", default="lm_ptbr.json")
    args = ap.parse_args()

    uni = Counter()
    bi = Counter()
    superficie = defaultdict(Counter)  # norm -> {forma acentuada: contagem}

    fontes = []
    if args.tatoeba:
        fontes.append((args.tatoeba, True, args.peso_tatoeba))
    if args.opensubs:
        fontes.append((args.opensubs, False, 1))
    if not fontes:
        ap.error("informe --tatoeba e/ou --opensubs")

    for caminho, tatoeba, peso in fontes:
        n = 0
        for frase in linhas(caminho, tatoeba):
            n += 1
            ant = None
            for t in tokens_da_frase(frase):
                if t is None:
                    ant = None
                    continue
                norm = sem_acento(t)
                uni[norm] += peso
                superficie[norm][t] += peso
                if ant is not None:
                    bi[(ant, norm)] += peso
                ant = norm
        print(f"[*] {caminho}: {n} frases lidas")

    vocab = [(p, c) for p, c in uni.items() if c >= args.min_uni]
    vocab.sort(key=lambda x: -x[1])
    vocab = vocab[:args.max_vocab]
    mais_frequentes = {p for p, _ in vocab[:args.bi_palavras]}
    vocab.sort(key=lambda x: x[0])  # ordem alfabética: o runtime usa bisect por prefixo
    indice = {p: i for i, (p, _) in enumerate(vocab)}

    por_ant = defaultdict(list)
    for (a, b), c in bi.items():
        if c >= args.min_bi and a in mais_frequentes and b in indice:
            por_ant[a].append((b, c))
    bigramas = {}
    for a, lst in por_ant.items():
        lst.sort(key=lambda x: -x[1])
        plano = []
        for b, c in lst[:args.bi_por_palavra]:
            plano += [indice[b], c]
        bigramas[str(indice[a])] = plano

    saida = {
        "versao": 1,
        "total": sum(c for _, c in vocab),
        "v": [[p, superficie[p].most_common(1)[0][0], c] for p, c in vocab],
        "b": bigramas,
    }
    with open(args.saida, "w", encoding="utf-8") as f:
        json.dump(saida, f, ensure_ascii=False, separators=(",", ":"))
    print(f"[+] {len(vocab)} palavras, {len(bigramas)} palavras com bigramas -> {args.saida}")


if __name__ == "__main__":
    main()
