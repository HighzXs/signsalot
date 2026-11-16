"""Leitor de Libras com a tela web.

Uso:
    python app.py                 abre a janela do aplicativo
    python app.py --demo          a tela "Começar" já usa fotos do dataset, sem câmera
    python app.py --navegador     abre no navegador em vez de numa janela própria
    python app.py --so-servidor   só liga o servidor local (para testes)

A janela é o WebView2 do Windows (pacote pywebview). O programa roda inteiro
neste computador: o servidor escuta só em 127.0.0.1 e nenhuma imagem é salva.
Para o jeito antigo, numa janela do OpenCV, use `python reconhecer.py`.
"""

import argparse
import sys
import time
import webbrowser

from libras import config
from libras.leitor import criar_leitor
from libras.web import Servidor

TITULO = "Leitor de Libras"


def ler_argumentos():
    p = argparse.ArgumentParser(description="Leitor de Libras com tela web.")
    p.add_argument("--camera", type=int, default=None, help="número da câmera (padrão: a última usada, ou 0)")
    p.add_argument("--demo", action="store_true", help="usa fotos do dataset em vez da câmera")
    p.add_argument("--modelo", default=config.ARQUIVO_CLASSIFICADOR)
    p.add_argument("--sem-idioma", action="store_true", help="desliga o motor de linguagem")
    p.add_argument("--navegador", action="store_true", help="abre no navegador padrão")
    p.add_argument("--so-servidor", action="store_true", help="só liga o servidor (testes)")
    p.add_argument("--porta", type=int, default=0, help="porta local (padrão: uma livre)")
    return p.parse_args()


def esperar_no_navegador(url):
    print(f"Leitor de Libras em {url}\nCtrl+C para sair.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


def main():
    args = ler_argumentos()
    leitor = criar_leitor(args.modelo, com_idioma=not args.sem_idioma)
    servidor = Servidor(leitor, camera=args.camera, demo=args.demo, porta=args.porta)
    url = servidor.iniciar()
    entrada = url + ("/?demo=1" if args.demo else "/")
    try:
        if args.so_servidor:
            esperar_no_navegador(entrada)
        elif args.navegador:
            webbrowser.open(entrada)
            esperar_no_navegador(entrada)
        else:
            try:
                import webview
            except ImportError:
                print("Sem o pacote pywebview (pip install pywebview): abrindo no navegador.")
                webbrowser.open(entrada)
                esperar_no_navegador(entrada)
            else:
                webview.create_window(TITULO, entrada, width=1360, height=860,
                                      min_size=(980, 640), background_color="#0e0e0f")
                webview.start()
    finally:
        servidor.fechar()
    return 0


if __name__ == "__main__":
    sys.exit(main())
