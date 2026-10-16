"""Teste offline do motor de linguagem (sem câmera, sem abrir o main.py).

    python teste_motor_linguagem.py

Extrai do main.py só o bloco "MOTOR DE LINGUAGEM" e o executa isolado, com
vetores de probabilidade simulados no lugar da saída do Random Forest.
"""
import json
import os
import unicodedata
from bisect import bisect_left

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
fonte = open(os.path.join(AQUI, "main.py"), encoding="utf-8").read()
ini = fonte.index("# --- MOTOR DE LINGUAGEM")
fim = fonte.index("# --- FUNÇÕES DE DEGRADÊ")
ns = {"os": os, "json": json, "np": np, "unicodedata": unicodedata, "bisect_left": bisect_left,
      "__file__": os.path.join(AQUI, "main.py")}
exec(fonte[ini:fim], ns)

lm = ns["ModeloLinguagem"](ns["CAMINHO_LM"])
CLASSES = [chr(65 + i) for i in range(26)]
IDX = ns["indices_das_letras"](CLASSES)


def vetor(**probs):
    """Probabilidades da câmera por letra; o resto é dividido igualmente."""
    p = np.zeros(26)
    for letra, v in probs.items():
        p[ord(letra) - 65] = v
    resto = (1.0 - p.sum()) / (26 - len(probs))
    p[p == 0] = resto
    return p


def decidir(prefixo, ant, p_cam):
    ant_idx = lm.indice_palavra(ant)
    mult26 = lm.multiplicador(prefixo, ant_idx)
    mult = np.where(IDX >= 0, mult26[np.maximum(IDX, 0)], 1.0)
    i, conf, apoio = ns["aplicar_idioma"](p_cam, mult)
    return CLASSES[i], conf, apoio


falhas = []


def conferir(nome, ok, detalhe=""):
    print(("[ok]  " if ok else "[ERRO]") + f" {nome} {detalhe}")
    if not ok:
        falhas.append(nome)


# 1) depois de "AM", câmera em dúvida entre O e U -> idioma desempata para O
letra, conf, apoio = decidir("am", None, vetor(O=0.40, U=0.40))
conferir("AM + (O 40% / U 40%) -> O", letra == "O" and apoio, f"(escolheu {letra}, {conf:.0f}%)")

# 2) Z pouco confiante depois de "AM" perde para a letra válida
letra, conf, apoio = decidir("am", None, vetor(Z=0.50, O=0.40))
conferir("AM + (Z 50% / O 40%) -> O", letra == "O", f"(escolheu {letra}, {conf:.0f}%)")

# 3) Z muito confiante passa mesmo com a penalidade
letra, conf, apoio = decidir("am", None, vetor(Z=0.90, O=0.05))
conferir("AM + (Z 90% / O 5%) -> Z", letra == "Z" and apoio, f"(escolheu {letra}, {conf:.0f}%)")

# 4) prefixo fora do dicionário (nome próprio/sigla): nenhuma penalidade
mult = lm.multiplicador("qzk", None)
conferir("prefixo fora do dicionário -> M = 1", bool(np.all(mult == 1.0)))

# 5) início de palavra sem contexto: só bônus, nunca penalidade
mult = lm.multiplicador("", None)
conferir("início de palavra -> M >= 1", bool(np.all(mult >= 1.0)))

# 6) piso da câmera: o idioma não cria letra que a câmera quase não viu
letra, conf, apoio = decidir("am", None, vetor(Z=0.30, O=0.15, I=0.15))
conferir("piso da câmera impede letra com <20% bruto", not apoio or conf == 0.0 or letra == "Z",
         f"(escolheu {letra}, apoio={apoio})")

# 7) bigrama: depois de "bom", a primeira letra D (dia) ganha bônus e dia é sugerido
ant = lm.indice_palavra("bom")
mult = lm.multiplicador("", ant)
conferir("depois de 'bom': M(D) é o maior", int(np.argmax(mult)) == ord("D") - 65,
         f"(maior = {chr(65 + int(np.argmax(mult)))})")
sug = lm.sugerir("", ant)
conferir("depois de 'bom': sugere DIA", "DIA" in sug, f"(sugestões: {sug})")

# 8) sugestões por prefixo
sug = lm.sugerir("am", None)
conferir("prefixo 'am' sugere AMOR ou AMIGO", any(s in sug for s in ("AMOR", "AMIGO", "AMIGOS")), f"({sug})")

# 9) acento: AMANHA vira AMANHÃ ao sugerir
sug = lm.sugerir("amanh", None)
conferir("sugestão volta com acento (AMANHÃ)", "AMANHÃ" in sug, f"({sug})")

print()
print("FALHAS:", falhas if falhas else "nenhuma")
raise SystemExit(1 if falhas else 0)
