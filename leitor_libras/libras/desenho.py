"""Funções pequenas para desenhar na imagem da câmera."""

import unicodedata

import cv2

FONTE = cv2.FONT_HERSHEY_SIMPLEX

# Cores no formato do OpenCV: (azul, verde, vermelho).
BRANCO = (255, 255, 255)
PRETO = (0, 0, 0)
VERDE = (80, 220, 80)
AMARELO = (0, 215, 255)
VERMELHO = (60, 60, 230)
CINZA = (150, 150, 150)

# Quais dos 21 pontos são ligados por um "osso" no desenho da mão.
CONEXOES = (
    (0, 1), (1, 2), (2, 3), (3, 4),            # polegar
    (0, 5), (5, 6), (6, 7), (7, 8),            # indicador
    (5, 9), (9, 10), (10, 11), (11, 12),       # médio
    (9, 13), (13, 14), (14, 15), (15, 16),     # anelar
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # mínimo e palma
)


def sem_acento(texto):
    """As fontes do OpenCV só têm letras sem acento; "ç" e "ã" virariam "?"."""
    return unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode("ascii")


def escrever(frame, texto, posicao, escala=0.6, cor=BRANCO, espessura=2, fundo=PRETO):
    """Escreve um texto com um fundo escuro, para ler em qualquer cenário."""
    texto = sem_acento(texto)
    (largura, altura), base = cv2.getTextSize(texto, FONTE, escala, espessura)
    x, y = posicao
    if fundo is not None:
        cv2.rectangle(frame, (x - 5, y - altura - 6), (x + largura + 5, y + base + 3), fundo, -1)
    cv2.putText(frame, texto, (x, y), FONTE, escala, cor, espessura, cv2.LINE_AA)


def desenhar_mao(frame, pontos, cor=VERDE):
    """Desenha o esqueleto da mão: mostra ao usuário o que o computador vê."""
    altura, largura = frame.shape[:2]
    pixels = [(int(p[0] * largura), int(p[1] * altura)) for p in pontos]
    for a, b in CONEXOES:
        cv2.line(frame, pixels[a], pixels[b], cor, 2, cv2.LINE_AA)
    for ponto in pixels:
        cv2.circle(frame, ponto, 3, BRANCO, -1, cv2.LINE_AA)


def barra(frame, x, y, largura, altura, fracao, cor=VERDE):
    """Barra de progresso (fracao de 0 a 1)."""
    fracao = max(0.0, min(1.0, float(fracao)))
    cv2.rectangle(frame, (x, y), (x + largura, y + altura), PRETO, -1)
    cv2.rectangle(frame, (x, y), (x + int(largura * fracao), y + altura), cor, -1)
    cv2.rectangle(frame, (x, y), (x + largura, y + altura), BRANCO, 1)
