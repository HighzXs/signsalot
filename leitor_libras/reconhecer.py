"""Etapa 5 — reconhecimento em tempo real pela webcam.

Uso:
    python reconhecer.py

Faça a letra e segure por ~1 segundo: quando a barra enche, a letra entra no
texto. Para repetir a mesma letra ("RR"), desfaça a mão por um instante e
faça de novo. Tirar a mão da frente da câmera por 2 s fecha a palavra.

Teclas: ESPAÇO = espaço | BACKSPACE = apaga | C = limpa tudo | P = liga/desliga
o motor de linguagem | 1-3 = aceita sugestão | ESC = sai
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from libras import config, desenho
from libras.camera import abrir_camera, exigir_janela_opencv, janela_fechada
from libras.detector import DetectorMaos
from libras.estabilizador import EstabilizadorLetras, MontadorTexto
from libras.features import extrair_features
from libras.leitor import carregar_linguagem, carregar_movimento, classificar
from libras.modelo import carregar_modelo, preparar_para_tempo_real

JANELA = "Leitor de Libras"
TECLA_ESC, TECLA_ESPACO, TECLA_BACKSPACE = 27, 32, 8


def ler_argumentos():
    p = argparse.ArgumentParser(description="Reconhece o alfabeto de Libras pela webcam.")
    p.add_argument("--camera", type=int, default=0, help="número da câmera (padrão: 0)")
    p.add_argument("--modelo", type=Path, default=config.ARQUIVO_CLASSIFICADOR)
    p.add_argument("--modelo-movimento", type=Path, default=config.ARQUIVO_MODELO_MOVIMENTO,
                   help="modelo da fase 2 (J e Z); usado só se o arquivo existir")
    p.add_argument("--tempo", type=float, default=config.TEMPO_ESTAVEL,
                   help="segundos que a letra precisa ficar estável (padrão: 1.0)")
    p.add_argument("--confianca", type=float, default=config.CONFIANCA_MINIMA,
                   help="confiança mínima, de 0 a 1 (padrão: 0.6)")
    p.add_argument("--mao", choices=("auto", "direita", "esquerda"), default="auto",
                   help="force o lado se o MediaPipe errar a mão (padrão: auto)")
    p.add_argument("--sem-idioma", action="store_true",
                   help="desliga o motor de linguagem (só a câmera decide a letra)")
    p.add_argument("--pausa-espaco", type=float, default=config.PAUSA_PARA_ESPACO,
                   help="segundos sem mão para fechar a palavra; 0 desliga (padrão: 2.0)")
    return p.parse_args()


def desenhar_tela(frame, letra, confianca, valida, estabilizador, texto, fps, piscar,
                  motor=None, letra_camera=None):
    altura, largura = frame.shape[:2]
    if letra is None:
        desenho.escrever(frame, "mostre a mao", (20, 45), cor=desenho.CINZA)
    else:
        cor = desenho.VERDE if valida else desenho.CINZA
        cv2.putText(frame, letra, (20, 110), desenho.FONTE, 3.0, desenho.PRETO, 12, cv2.LINE_AA)
        cv2.putText(frame, letra, (20, 110), desenho.FONTE, 3.0, cor, 5, cv2.LINE_AA)
        desenho.escrever(frame, f"{confianca:.0%}" + ("" if valida else " (incerto)"), (120, 60), cor=cor)

    # Barra que enche enquanto a letra fica estável.
    cor_barra = desenho.AMARELO if estabilizador.bloqueada is None else desenho.VERDE
    desenho.barra(frame, 20, 130, 220, 14, estabilizador.progresso, cor_barra)
    if piscar:
        cv2.rectangle(frame, (2, 2), (largura - 3, altura - 3), desenho.VERDE, 4)

    # Texto montado: mostra o final, que é onde as letras novas entram.
    visivel = (texto.texto + "_")[-34:]
    cv2.rectangle(frame, (0, altura - 78), (largura, altura - 32), desenho.PRETO, -1)
    cv2.putText(frame, desenho.sem_acento(visivel), (12, altura - 44), desenho.FONTE, 1.0,
                desenho.BRANCO, 2, cv2.LINE_AA)
    desenho.escrever(frame, "ESPACO=espaco BACKSPACE=apaga C=limpa P=idioma ESC=sai",
                     (12, altura - 10), escala=0.45, espessura=1)
    if motor is not None:
        if letra and letra_camera and letra != letra_camera:
            desenho.escrever(frame, f"camera {letra_camera} -> idioma {letra}", (12, altura - 90),
                             escala=0.45, espessura=1, cor=desenho.AMARELO)
        if motor.sugestoes:
            sugestoes = "  ".join(f"{i + 1} {p}" for i, p in enumerate(motor.sugestoes))
            desenho.escrever(frame, sugestoes, (12, altura - 112), escala=0.5, espessura=1,
                             cor=desenho.VERDE)
    desenho.escrever(frame, f"{fps:.0f} fps", (largura - 80, 25), escala=0.45, espessura=1, cor=desenho.CINZA)


def main():
    args = ler_argumentos()
    exigir_janela_opencv()

    classificador, info = carregar_modelo(args.modelo)
    classificador = preparar_para_tempo_real(classificador)
    print(f"Modelo: {args.modelo} | letras: {''.join(info.get('classes', []))}")
    if "acuracia_validacao" in info:
        print(f"Acurácia estimada no treino ({info['validacao']}): {info['acuracia_validacao']:.1%}")

    movimento = carregar_movimento(args.modelo_movimento)
    estabilizador = EstabilizadorLetras(tempo_estavel=args.tempo)
    texto = MontadorTexto()
    motor = None if args.sem_idioma else carregar_linguagem(config.ARQUIVO_LINGUAGEM, classificador.classes_)
    idioma_ligado = motor is not None

    camera = abrir_camera(args.camera)
    ultima_vez_com_mao = time.monotonic()
    ultimo_aceite = -10.0
    espaco_feito = False   # o espaço automático desta ausência da mão já foi posto?
    instante_anterior = time.monotonic()
    fps = 0.0

    try:
        with DetectorMaos(max_maos=1) as detector:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("A câmera parou de enviar imagens.")
                    break
                # Espelhado, igual à captura: o modelo precisa ver no uso o
                # mesmo tipo de imagem que viu no treino.
                frame = cv2.flip(frame, 1)
                maos = detector.detectar(frame)
                mao = maos[0] if maos else None
                agora = time.monotonic()

                letra, confianca, valida, letra_camera = None, 0.0, None, None
                lado = None
                if mao is not None:
                    lado = mao.lado if args.mao == "auto" else args.mao
                    letra, confianca, valida, letra_camera = classificar(
                        classificador, mao, lado, args.confianca,
                        motor if idioma_ligado else None, texto.texto)
                    ultima_vez_com_mao = agora
                    espaco_feito = False
                    desenho.desenhar_mao(frame, mao.pontos)
                elif (args.pausa_espaco > 0 and not espaco_feito
                      and agora - ultima_vez_com_mao >= args.pausa_espaco):
                    # Mão fora da câmera por um tempo = fim da palavra.
                    # Só uma vez por ausência: senão o espaço voltaria logo
                    # depois de o usuário apagar com BACKSPACE.
                    texto.espaco()
                    espaco_feito = True

                # Letras paradas: só valem depois de ~1 s estáveis.
                aceita = estabilizador.atualizar(valida, agora)

                # Letras com movimento (fase 2, opcional).
                if movimento is not None:
                    com_movimento = movimento.atualizar(mao, agora, lado)
                    if com_movimento is not None:
                        aceita = com_movimento
                        # Zera a letra parada: os frames do gesto não podem
                        # virar também uma letra parada logo em seguida.
                        estabilizador.reiniciar()

                if aceita is not None:
                    texto.adicionar_letra(aceita)
                    ultimo_aceite = agora

                # Média móvel do FPS, só para acompanhar o desempenho.
                fps = 0.9 * fps + 0.1 / max(agora - instante_anterior, 1e-6)
                instante_anterior = agora

                if motor is not None:
                    motor.atualizar_contexto(texto.texto)   # sugestões também com a mão fora
                desenhar_tela(frame, letra, confianca, valida, estabilizador, texto, fps,
                              piscar=agora - ultimo_aceite < 0.25,
                              motor=motor if idioma_ligado else None, letra_camera=letra_camera)
                cv2.imshow(JANELA, frame)

                tecla = cv2.waitKey(1) & 0xFF
                if tecla == TECLA_ESC or janela_fechada(JANELA):
                    break
                if tecla == TECLA_ESPACO:
                    texto.espaco()
                elif tecla == TECLA_BACKSPACE:
                    texto.apagar()
                elif tecla in (ord("c"), ord("C")):
                    texto.limpar()
                elif tecla in (ord("p"), ord("P")) and motor is not None:
                    idioma_ligado = not idioma_ligado
                    estabilizador.reiniciar()   # a letra da conta antiga não vale na nova
                    print(f"Motor de linguagem {'ligado' if idioma_ligado else 'desligado'}.")
                elif (idioma_ligado and motor.sugestoes
                      and ord("1") <= tecla < ord("1") + len(motor.sugestoes)):
                    texto.substituir_palavra_atual(motor.sugestoes[tecla - ord("1")])
    finally:
        camera.release()
        cv2.destroyAllWindows()

    print(f"\nTexto final: {texto.texto.strip()}")


if __name__ == "__main__":
    main()
