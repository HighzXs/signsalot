"""Importa FOTOS de letras (ex.: um dataset baixado da internet) para o CSV.

Uso:
    python importar_imagens.py PASTA --pessoa ds_mendeley

A pasta deve ter uma subpasta por letra:
    PASTA/A/*.jpg   PASTA/B/*.jpg   ...

Cada foto passa pelo mesmo MediaPipe da webcam; só os 21 pontos da mão vão
para dados/amostras.csv. As fotos em si não são copiadas.

ATENÇÃO — leia antes de confiar nesses dados:
  * Todas as fotos de uma importação contam como UMA pessoa (--pessoa).
    Datasets públicos raramente dizem quem é quem, e muitos têm um único
    sinalizador. Isso NÃO substitui gravar pessoas diferentes.
  * Confira se o dataset é de Libras mesmo. Vários são de ASL (língua de
    sinais americana), que só coincide com Libras em parte das letras.
  * O teste honesto continua sendo: treinar com os dados importados e
    avaliar com gravações suas (python avaliar.py).
"""

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from libras import config, dados
from libras.detector import DetectorMaos

EXTENSOES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LADO_MINIMO = 400  # fotos menores que isso são ampliadas antes da detecção


def ler_argumentos():
    p = argparse.ArgumentParser(description="Importa fotos de letras para o CSV de amostras.")
    p.add_argument("pasta", type=Path, help="pasta com uma subpasta por letra (A, B, C...)")
    p.add_argument("--pessoa", required=True,
                   help="nome para a origem das fotos (ex.: ds_mendeley). Conta como UMA pessoa")
    p.add_argument("--condicao", default="internet", help="descrição livre (padrão: internet)")
    p.add_argument("--max-por-letra", type=int, default=300,
                   help="limite de fotos por letra, para uma origem não dominar o treino (padrão: 300)")
    p.add_argument("--mao", choices=("auto", "direita", "esquerda"), default="auto")
    p.add_argument("--dados", type=Path, default=config.ARQUIVO_AMOSTRAS)
    p.add_argument("--acrescentar", action="store_true",
                   help="permite importar de novo com um --pessoa que já existe no CSV")
    return p.parse_args()


def ler_imagem(caminho):
    """Lê a foto. cv2.imread falha no Windows com acentos no caminho;
    ler os bytes e decodificar funciona sempre."""
    try:
        return cv2.imdecode(np.fromfile(str(caminho), dtype=np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None


def escolher_fotos(pasta_letra, limite):
    """Lista as fotos da letra; se houver demais, pega espalhadas pela lista.

    Por quê espalhadas: fotos vizinhas costumam ser quase iguais (tiradas em
    sequência). Pegar só as primeiras daria pouca variedade.
    """
    fotos = sorted(f for f in pasta_letra.rglob("*") if f.suffix.lower() in EXTENSOES)
    if limite > 0 and len(fotos) > limite:
        indices = np.linspace(0, len(fotos) - 1, limite).round().astype(int)
        fotos = [fotos[i] for i in indices]
    return fotos


def main():
    args = ler_argumentos()
    if not args.pasta.is_dir():
        raise SystemExit(f"Pasta não encontrada: {args.pasta}")

    pessoa = dados.limpar_nome(args.pessoa)
    condicao = dados.limpar_nome(args.condicao, padrao="internet")
    if not args.acrescentar and any(a.pessoa == pessoa for a in dados.carregar_amostras(args.dados)):
        # Importar duas vezes a mesma pasta duplicaria as amostras e inflaria
        # a acurácia sem ninguém perceber.
        raise SystemExit(f'Já existem amostras de "{pessoa}" em {args.dados}.\n'
                         "Use outro --pessoa ou confirme com --acrescentar.")

    # Só subpastas cujo nome é uma letra parada. J e Z precisam de movimento.
    pastas = {}
    for sub in sorted(p for p in args.pasta.iterdir() if p.is_dir()):
        letra = sub.name.strip().upper()
        if letra in config.LETRAS_ESTATICAS:
            pastas[letra] = sub
        else:
            print(f"  (ignorando a pasta {sub.name}: não é uma letra parada)")
    if not pastas:
        raise SystemExit("Nenhuma subpasta com nome de letra (A, B, C...) foi encontrada.")

    sessao = "importado-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    importadas, sem_mao = Counter(), Counter()

    # modo_video=False: são fotos independentes, não um vídeo.
    with DetectorMaos(max_maos=1, modo_video=False) as detector:
        for letra, pasta_letra in pastas.items():
            amostras = []
            for foto in escolher_fotos(pasta_letra, args.max_por_letra):
                imagem = ler_imagem(foto)
                if imagem is None:
                    sem_mao[letra] += 1
                    continue
                # O MediaPipe erra muito em fotos pequenas (ex.: 200x200).
                # Ampliar ajuda a detecção e não muda os pontos, que são
                # proporcionais ao tamanho da imagem.
                menor_lado = min(imagem.shape[:2])
                if menor_lado < LADO_MINIMO:
                    fator = LADO_MINIMO / menor_lado
                    imagem = cv2.resize(imagem, None, fx=fator, fy=fator, interpolation=cv2.INTER_CUBIC)
                # A foto NÃO é espelhada aqui. Não precisa: o lado que o
                # MediaPipe informa segue a geometria da imagem, e a mão
                # "esquerda" é espelhada nas features. Foto e webcam acabam
                # na mesma forma padrão.
                maos = detector.detectar(imagem)
                if not maos:
                    sem_mao[letra] += 1
                    continue
                mao = maos[0]
                amostras.append(dados.Amostra(
                    letra=letra, pessoa=pessoa, sessao=sessao, condicao=condicao,
                    mao=mao.lado if args.mao == "auto" else args.mao,
                    largura=mao.largura, altura=mao.altura,
                    momento=datetime.now().isoformat(timespec="milliseconds"),
                    pontos=mao.pontos,
                ))
            if amostras:
                dados.salvar_amostras(amostras, args.dados)  # salva letra a letra
            importadas[letra] = len(amostras)
            print(f"  {letra}: {len(amostras)} importadas, {sem_mao[letra]} sem mão detectada")

    total = sum(importadas.values())
    print(f"\n{total} amostras de {len([l for l in importadas if importadas[l]])} letras "
          f'salvas em {args.dados} como pessoa "{pessoa}".')
    faltando = [letra for letra in config.LETRAS_ESTATICAS if not importadas[letra]]
    if faltando:
        print(f"Letras SEM amostras nesta importação: {', '.join(faltando)}")
    print("Lembrete: isso conta como uma pessoa só. Grave a si mesmo e rode avaliar.py.")


if __name__ == "__main__":
    main()
