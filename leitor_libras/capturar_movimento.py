"""Fase 2 — grava sequências dos sinais com movimento (J, Z e "NADA").

Uso:
    python capturar_movimento.py --pessoa ana

Cada ESPAÇO grava algumas sequências seguidas. Para cada uma: "prepare"
(1 s) e depois ~1,5 s de gravação — faça o sinal UMA vez nesse tempo.

A classe NADA é obrigatória: grave nela tudo o que NÃO é J nem Z (letras
paradas, trocar de uma letra para outra, mexer a mão à toa). Sem ela a rede
chamaria qualquer movimento de J ou Z.
"""

import argparse
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from libras import config, dados, desenho, sequencias
from libras.camera import abrir_camera, exigir_janela_opencv, janela_fechada
from libras.detector import DetectorMaos

JANELA = "Leitor de Libras - captura de movimento"
TEMPO_PREPARAR = 1.0
TECLA_ESC, TECLA_ESPACO, TECLA_TAB, TECLA_BACKSPACE = 27, 32, 9, 8


def ler_argumentos():
    p = argparse.ArgumentParser(description="Grava sequências de sinais com movimento.")
    p.add_argument("--pessoa", required=True, help="quem está gravando (ex.: ana ou p01)")
    p.add_argument("--condicao", default="padrao", help="descrição livre da cena")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--mao", choices=("auto", "direita", "esquerda"), default="auto")
    p.add_argument("--sinais", default=",".join(sequencias.SINAIS_PADRAO),
                   help="sinais separados por vírgula (padrão: J,Z,NADA)")
    p.add_argument("--repeticoes", type=int, default=5,
                   help="sequências gravadas a cada ESPAÇO (padrão: 5)")
    p.add_argument("--pasta", type=Path, default=config.PASTA_SEQUENCIAS)
    return p.parse_args()


def main():
    args = ler_argumentos()
    exigir_janela_opencv()

    pessoa = dados.limpar_nome(args.pessoa)
    condicao = dados.limpar_nome(args.condicao, padrao="padrao")
    sessao = datetime.now().strftime("%Y%m%d-%H%M%S")
    sinais = [s.strip().upper() for s in args.sinais.split(",") if s.strip()]
    if not sinais:
        raise SystemExit("Nenhum sinal em --sinais.")
    contagem = sequencias.contar_sequencias(args.pasta)

    print(f"Pessoa: {pessoa} | condição: {condicao} | sessão: {sessao}")
    print("Teclas: TAB (ou a 1ª letra do sinal) = escolhe | ESPAÇO = grava | "
          "BACKSPACE = apaga a última | ESC = sai")

    camera = abrir_camera(args.camera)
    indice = 0
    estado = "esperando"     # esperando -> preparar -> gravando -> (preparar | esperando)
    inicio_estado = 0.0
    restantes = 0
    tempos, pontos, lados = [], [], []
    tamanho_frame = (config.LARGURA_CAMERA, config.ALTURA_CAMERA)
    salvos = []              # arquivos desta execução, para o BACKSPACE
    aviso, aviso_ate = "", 0.0

    try:
        with DetectorMaos(max_maos=1) as detector:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("A câmera parou de enviar imagens.")
                    break
                frame = cv2.flip(frame, 1)
                maos = detector.detectar(frame)
                mao = maos[0] if maos else None
                agora = time.monotonic()
                sinal = sinais[indice]

                if estado == "preparar" and agora - inicio_estado >= TEMPO_PREPARAR:
                    estado, inicio_estado = "gravando", agora
                    tempos, pontos, lados = [], [], []

                if estado == "gravando":
                    if mao is not None:
                        tempos.append(agora - inicio_estado)
                        pontos.append(mao.pontos)
                        lados.append(mao.lado if args.mao == "auto" else args.mao)
                        tamanho_frame = (mao.largura, mao.altura)
                    if agora - inicio_estado >= sequencias.DURACAO:
                        # Só guarda se a mão apareceu na maior parte da janela.
                        completa = (len(tempos) >= sequencias.MINIMO_FRAMES
                                    and tempos[-1] - tempos[0] >= 0.6 * sequencias.DURACAO)
                        if completa:
                            caminho = sequencias.salvar_sequencia(
                                sinal, pessoa, sessao, condicao,
                                Counter(lados).most_common(1)[0][0],
                                tamanho_frame[0], tamanho_frame[1],
                                tempos, np.stack(pontos), args.pasta,
                            )
                            salvos.append((sinal, caminho))
                            contagem[sinal] += 1
                            restantes -= 1
                            aviso = f"{sinal} salvo ({contagem[sinal]})"
                        else:
                            aviso = "a mao sumiu durante a gravacao: repetindo"
                        aviso_ate = agora + 1.5
                        estado = "preparar" if restantes > 0 else "esperando"
                        inicio_estado = agora

                # ---------------- desenho ----------------
                altura = frame.shape[0]
                if mao is not None:
                    desenho.desenhar_mao(frame, mao.pontos)
                resumo = "  ".join(f"{s}:{contagem[s]}" for s in sinais)
                desenho.escrever(frame, f"{resumo}   (meta {config.META_AMOSTRAS})", (12, 25), escala=0.5)
                cv2.putText(frame, sinal, (20, 110), desenho.FONTE, 2.2, desenho.PRETO, 10, cv2.LINE_AA)
                cv2.putText(frame, sinal, (20, 110), desenho.FONTE, 2.2, desenho.BRANCO, 4, cv2.LINE_AA)

                if estado == "esperando":
                    mensagem, cor = f"ESPACO = gravar {args.repeticoes} sequencias", desenho.BRANCO
                elif estado == "preparar":
                    mensagem, cor = "Prepare...", desenho.AMARELO
                else:
                    mensagem, cor = "GRAVANDO: faca o sinal UMA vez", desenho.VERMELHO
                    desenho.barra(frame, 20, altura - 95, 300, 12,
                                  (agora - inicio_estado) / sequencias.DURACAO, desenho.VERMELHO)
                desenho.escrever(frame, mensagem, (20, altura - 60), cor=cor)
                if sinal == sequencias.CLASSE_NADA:
                    desenho.escrever(frame, "NADA = letras paradas, trocas de letra, mao a toa",
                                     (20, 140), escala=0.45, espessura=1, cor=desenho.AMARELO)
                if mao is None:
                    desenho.escrever(frame, "mao nao detectada", (20, 170), cor=desenho.VERMELHO)
                if agora < aviso_ate:
                    desenho.escrever(frame, aviso, (20, altura - 110), cor=desenho.VERDE)
                desenho.escrever(frame, "TAB=proximo sinal BACKSPACE=apaga ultima ESC=sai",
                                 (20, altura - 20), escala=0.45, espessura=1)

                cv2.imshow(JANELA, frame)
                tecla = cv2.waitKey(1) & 0xFF
                if tecla == TECLA_ESC or janela_fechada(JANELA):
                    break
                if tecla == TECLA_ESPACO:
                    if estado == "esperando":
                        estado, inicio_estado, restantes = "preparar", agora, max(1, args.repeticoes)
                    else:
                        estado, restantes = "esperando", 0  # cancela o que faltava
                elif estado == "esperando":
                    if tecla == TECLA_TAB:
                        indice = (indice + 1) % len(sinais)
                    elif tecla == TECLA_BACKSPACE and salvos:
                        sinal_apagado, caminho = salvos.pop()
                        caminho.unlink(missing_ok=True)
                        contagem[sinal_apagado] -= 1
                        aviso, aviso_ate = f"ultima sequencia de {sinal_apagado} apagada", agora + 1.5
                    else:
                        iniciais = [s[0] for s in sinais]
                        if chr(tecla).upper() in iniciais:
                            indice = iniciais.index(chr(tecla).upper())
    finally:
        camera.release()
        cv2.destroyAllWindows()

    print(f"\nSequências em {args.pasta}: " + ", ".join(f"{s} {contagem[s]}" for s in sinais))
    print("Próximo passo: python treinar_movimento.py")


if __name__ == "__main__":
    main()
