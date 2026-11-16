"""Leitor de Libras com a tela web.

Uso:
    python app.py                 abre a janela do aplicativo
    python app.py --demo          a tela "Começar" já usa fotos do dataset, sem câmera
    python app.py --navegador     abre no navegador em vez de numa janela própria
    python app.py --so-servidor   só liga o servidor local (para testes)
    python app.py --dados local   usa o banco de amostras deste computador, não o da nuvem
    python app.py --retreinar     treina o modelo de novo mesmo que nada tenha mudado

Por padrão o banco de amostras vem do GitHub (libras/nuvem.py). A cada abertura o
programa confere se o banco mudou; se mudou (ou se não há modelo), treina o
modelo de novo, o que leva alguns segundos. Sem internet usa a última cópia.

A janela é o WebView2 do Windows (pacote pywebview). O programa roda inteiro
neste computador: o servidor escuta só em 127.0.0.1 e nenhuma imagem é salva.
Para o jeito antigo, numa janela do OpenCV, use `python reconhecer.py`.
"""

import argparse
import sys
import time
import webbrowser

from pathlib import Path

from libras import config
from libras.leitor import criar_leitor
from libras.modelo import carregar_modelo
from libras.nuvem import obter_banco
from libras.treino import treinar_e_salvar
from libras.web import Servidor

TITULO = "Leitor de Libras"


def ler_argumentos():
    p = argparse.ArgumentParser(description="Leitor de Libras com tela web.")
    p.add_argument("--camera", type=int, default=None, help="número da câmera (padrão: a última usada, ou 0)")
    p.add_argument("--demo", action="store_true", help="usa fotos do dataset em vez da câmera")
    p.add_argument("--modelo", default=config.ARQUIVO_CLASSIFICADOR)
    p.add_argument("--dados", choices=("nuvem", "local"), default="nuvem",
                   help="de onde vem o banco de amostras (padrão: nuvem = GitHub)")
    p.add_argument("--retreinar", action="store_true", help="treina o modelo de novo")
    p.add_argument("--sem-idioma", action="store_true", help="desliga o motor de linguagem")
    p.add_argument("--navegador", action="store_true", help="abre no navegador padrão")
    p.add_argument("--so-servidor", action="store_true", help="só liga o servidor (testes)")
    p.add_argument("--porta", type=int, default=0, help="porta local (padrão: uma livre)")
    return p.parse_args()


def preparar_modelo(args):
    """Escolhe o banco de amostras e treina o modelo se ele estiver velho.

    O modelo guarda a "assinatura" do banco com que foi treinado. Se o banco da
    nuvem mudou (ou não há modelo), treina de novo; senão usa o que já existe.
    """
    banco = obter_banco(args.dados)
    modelo = Path(args.modelo)
    assinatura_atual = None
    if modelo.exists():
        try:
            assinatura_atual = carregar_modelo(modelo)[1].get("assinatura_dados")
        except SystemExit:
            pass   # modelo de outra versão das features: treina de novo
    if args.retreinar or assinatura_atual != banco["assinatura"]:
        print(f"Treinando o modelo com o banco ({banco['origem']}); leva alguns segundos...")
        inicio = time.monotonic()
        info = treinar_e_salvar(
            banco["caminho"], modelo,
            info_extra={"origem_dados": banco["origem"], "assinatura_dados": banco["assinatura"]},
            avisar=lambda *_: None)
        print(f"Modelo pronto: {info['n_amostras']} amostras, {len(info['classes'])} letras "
              f"({time.monotonic() - inicio:.0f} s).")
    else:
        print(f"Modelo já está em dia com o banco ({banco['origem']}).")


def esperar_no_navegador(url):
    print(f"Leitor de Libras em {url}\nCtrl+C para sair.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


def main():
    args = ler_argumentos()
    preparar_modelo(args)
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
