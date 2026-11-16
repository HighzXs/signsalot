"""Etapa 2 — grava amostras das letras de Libras pela webcam.

Uso:
    python capturar.py --pessoa ana --condicao luz_natural

Como funciona: escolha a letra, faça o sinal e aperte ESPAÇO. Depois de uma
contagem regressiva o programa grava uma "rajada" de amostras, pedindo
pequenas variações (perto, longe, inclinado). Repita com outras pessoas e em
outras iluminações (rodando de novo com outro --pessoa / --condicao).

O que é gravado: só os 21 pontos da mão (números). Nenhuma imagem é salva.
"""

import argparse
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2

from libras import config, dados, desenho
from libras.camera import abrir_camera, exigir_janela_opencv, janela_fechada
from libras.detector import DetectorMaos

JANELA = "Leitor de Libras - captura"

# Durante a rajada pedimos variações. Por quê: 25 amostras da mão imóvel são
# quase 25 cópias da mesma amostra, e o modelo não aprende nada com cópias.
DICAS = (
    "posicao normal",
    "chegue mais PERTO da camera",
    "va mais LONGE da camera",
    "incline um pouco a mao",
    "mova a mao para o lado",
)

TECLA_ESC, TECLA_ESPACO, TECLA_TAB, TECLA_BACKSPACE = 27, 32, 9, 8


def ler_argumentos():
    p = argparse.ArgumentParser(description="Grava amostras das letras de Libras pela webcam.")
    p.add_argument("--pessoa", required=True,
                   help="quem está gravando (ex.: ana ou p01). Use sempre o mesmo nome para a mesma pessoa")
    p.add_argument("--condicao", default="padrao",
                   help="descrição livre da cena: luz_forte, contra_luz, longe... (padrão: padrao)")
    p.add_argument("--camera", type=int, default=0, help="número da câmera (padrão: 0)")
    p.add_argument("--mao", choices=("auto", "direita", "esquerda"), default="auto",
                   help="force o lado se o MediaPipe errar a mão (padrão: auto)")
    p.add_argument("--letras", default="".join(config.LETRAS_ESTATICAS),
                   help="letras a gravar (padrão: as 24 letras paradas)")
    p.add_argument("--por-rajada", type=int, default=config.AMOSTRAS_POR_RAJADA,
                   help=f"amostras por ESPAÇO (padrão: {config.AMOSTRAS_POR_RAJADA})")
    p.add_argument("--dados", type=Path, default=config.ARQUIVO_AMOSTRAS,
                   help="arquivo CSV das amostras")
    return p.parse_args()


def escolher_letras(texto):
    """Limpa a lista de letras pedida e tira as que precisam de movimento."""
    letras = []
    for letra in texto.upper():
        if letra in config.ALFABETO and letra not in letras:
            letras.append(letra)
    com_movimento = [letra for letra in letras if letra in config.LETRAS_MOVIMENTO]
    if com_movimento:
        print(f"Aviso: {', '.join(com_movimento)} precisam de movimento; um frame parado "
              "não serve. Use capturar_movimento.py para elas.")
        letras = [letra for letra in letras if letra not in com_movimento]
    if not letras:
        raise SystemExit("Nenhuma letra válida em --letras.")
    return letras


def desenhar_faixa_de_letras(frame, letras, atual, total_por_letra):
    """Faixa no topo: verde = meta batida, amarelo = começou, cinza = nada."""
    largura = frame.shape[1]
    cv2.rectangle(frame, (0, 0), (largura, 30), desenho.PRETO, -1)
    passo = largura / len(letras)
    for i, letra in enumerate(letras):
        quantidade = total_por_letra[letra]
        if quantidade >= config.META_AMOSTRAS:
            cor = desenho.VERDE
        elif quantidade > 0:
            cor = desenho.AMARELO
        else:
            cor = desenho.CINZA
        x = int(i * passo + passo / 2) - 7
        if letra == atual:
            cv2.rectangle(frame, (x - 5, 3), (x + 19, 27), desenho.BRANCO, 1)
        cv2.putText(frame, letra, (x, 22), desenho.FONTE, 0.55, cor, 2, cv2.LINE_AA)


def main():
    args = ler_argumentos()
    exigir_janela_opencv()

    pessoa = dados.limpar_nome(args.pessoa)
    condicao = dados.limpar_nome(args.condicao, padrao="padrao")
    # Cada execução é uma "sessão". Serve para separar gravações de dias
    # diferentes da mesma pessoa.
    sessao = datetime.now().strftime("%Y%m%d-%H%M%S")
    letras = escolher_letras(args.letras)
    por_rajada = max(1, args.por_rajada)

    # Contagens do que já existe, para mostrar o progresso rumo à meta.
    existentes = dados.carregar_amostras(args.dados)
    total_por_letra = Counter(a.letra for a in existentes)
    pessoa_por_letra = Counter(a.letra for a in existentes if a.pessoa == pessoa)

    print(f"Pessoa: {pessoa} | condição: {condicao} | sessão: {sessao}")
    print("Teclas: letra = escolhe | TAB = próxima | ESPAÇO = grava | "
          "BACKSPACE = desfaz a última rajada | ESC = sai")

    camera = abrir_camera(args.camera)
    indice = 0
    estado = "esperando"      # esperando -> contagem -> gravando -> esperando
    inicio_contagem = 0.0
    proxima_amostra = 0.0
    rajada = []               # amostras da rajada atual (ainda não salvas)
    historico = []            # (letra, quantidade) das rajadas salvas, para desfazer
    aviso, aviso_ate = "", 0.0

    try:
        with DetectorMaos(max_maos=1) as detector:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("A câmera parou de enviar imagens.")
                    break
                # Espelha a imagem: fica igual a um espelho, que é mais natural,
                # e é o que o MediaPipe espera para decidir direita/esquerda.
                frame = cv2.flip(frame, 1)
                maos = detector.detectar(frame)
                mao = maos[0] if maos else None
                agora = time.monotonic()
                letra = letras[indice]

                if estado == "contagem" and agora - inicio_contagem >= config.CONTAGEM_REGRESSIVA:
                    estado, proxima_amostra = "gravando", agora

                if estado == "gravando":
                    # Uma amostra a cada ~0,12 s (e não a cada frame), para que
                    # as amostras sejam de fato diferentes entre si.
                    if mao is not None and agora >= proxima_amostra:
                        rajada.append(dados.Amostra(
                            letra=letra, pessoa=pessoa, sessao=sessao, condicao=condicao,
                            mao=mao.lado if args.mao == "auto" else args.mao,
                            largura=mao.largura, altura=mao.altura,
                            momento=datetime.now().isoformat(timespec="milliseconds"),
                            pontos=mao.pontos,
                        ))
                        proxima_amostra = agora + config.INTERVALO_ENTRE_AMOSTRAS
                    if len(rajada) >= por_rajada:
                        # Salva no fim de cada rajada: se o programa fechar,
                        # só se perde a rajada em andamento.
                        dados.salvar_amostras(rajada, args.dados)
                        historico.append((letra, len(rajada)))
                        total_por_letra[letra] += len(rajada)
                        pessoa_por_letra[letra] += len(rajada)
                        aviso, aviso_ate = f"{len(rajada)} amostras de {letra} salvas", agora + 2.0
                        rajada, estado = [], "esperando"

                # ---------------- desenho ----------------
                if mao is not None:
                    desenho.desenhar_mao(frame, mao.pontos)
                desenhar_faixa_de_letras(frame, letras, letra, total_por_letra)
                cv2.putText(frame, letra, (20, 130), desenho.FONTE, 3.0, desenho.PRETO, 12, cv2.LINE_AA)
                cv2.putText(frame, letra, (20, 130), desenho.FONTE, 3.0, desenho.BRANCO, 5, cv2.LINE_AA)
                desenho.escrever(frame, f"{pessoa}: {pessoa_por_letra[letra]}  |  total: "
                                        f"{total_por_letra[letra]}/{config.META_AMOSTRAS}", (120, 70))

                altura = frame.shape[0]
                if estado == "esperando":
                    mensagem, cor = f"ESPACO = gravar {por_rajada} amostras", desenho.BRANCO
                elif estado == "contagem":
                    falta = config.CONTAGEM_REGRESSIVA - (agora - inicio_contagem)
                    mensagem, cor = f"Prepare a mao... {falta:.0f}", desenho.AMARELO
                else:
                    dica = DICAS[min(len(rajada) * len(DICAS) // por_rajada, len(DICAS) - 1)]
                    mensagem, cor = f"GRAVANDO {len(rajada)}/{por_rajada}: {dica}", desenho.VERMELHO
                    desenho.barra(frame, 20, altura - 95, 300, 12, len(rajada) / por_rajada, desenho.VERMELHO)
                desenho.escrever(frame, mensagem, (20, altura - 60), cor=cor)

                if mao is None:
                    desenho.escrever(frame, "mao nao detectada", (120, 105), cor=desenho.VERMELHO)
                elif args.mao == "auto":
                    desenho.escrever(frame, f"mao {mao.lado}", (120, 105), escala=0.5, cor=desenho.CINZA)
                if agora < aviso_ate:
                    desenho.escrever(frame, aviso, (20, altura - 110), cor=desenho.VERDE)
                desenho.escrever(frame, "letra=escolhe TAB=proxima BACKSPACE=desfaz ESC=sai",
                                 (20, altura - 20), escala=0.45, espessura=1)

                cv2.imshow(JANELA, frame)
                tecla = cv2.waitKey(1) & 0xFF
                if tecla == TECLA_ESC or janela_fechada(JANELA):
                    break
                if tecla == TECLA_ESPACO:
                    if estado == "esperando":
                        estado, inicio_contagem, rajada = "contagem", agora, []
                    else:
                        # ESPAÇO de novo cancela: nada da rajada atual é salvo.
                        estado, rajada = "esperando", []
                        aviso, aviso_ate = "rajada cancelada", agora + 2.0
                elif estado == "esperando":
                    if tecla == TECLA_TAB:
                        indice = (indice + 1) % len(letras)
                    elif tecla == TECLA_BACKSPACE and historico:
                        letra_desfeita, quantidade = historico.pop()
                        removidas = dados.remover_ultimas(quantidade, args.dados)
                        total_por_letra[letra_desfeita] -= removidas
                        pessoa_por_letra[letra_desfeita] -= removidas
                        aviso, aviso_ate = f"{removidas} amostras de {letra_desfeita} apagadas", agora + 2.0
                    elif chr(tecla).upper() in letras:
                        indice = letras.index(chr(tecla).upper())
    finally:
        camera.release()
        cv2.destroyAllWindows()

    faltando = [f"{letra} ({total_por_letra[letra]})" for letra in letras
                if total_por_letra[letra] < config.META_AMOSTRAS]
    print(f"\nDados em {args.dados}")
    if faltando:
        print(f"Abaixo da meta de {config.META_AMOSTRAS}: " + ", ".join(faltando))
    else:
        print("Todas as letras bateram a meta. Próximo passo: python treinar.py")


if __name__ == "__main__":
    main()
