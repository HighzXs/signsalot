"""Banco de amostras na nuvem (GitHub): baixar, conferir e guardar uma cópia.

O app lê o banco de amostras do repositório no GitHub em vez do arquivo local.
Cuidados, porque o conteúdo vem da internet:

- só HTTPS e só o servidor `raw.githubusercontent.com` (nenhum outro endereço);
- o arquivo é só LIDO como tabela CSV: nada é executado nem "desserializado";
- tamanho máximo (100 MB) e cabeçalho conferido antes de aceitar;
- o arquivo novo só substitui a cópia antiga depois de passar nas conferências
  (escreve num temporário e troca no fim), então uma falha não estraga a cópia;
- sem internet o programa continua com a última cópia baixada.

Este arquivo não usa câmera nem janela.
"""

import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from . import config, dados

REPOSITORIO = "HighzXs/signsalot"
RAMO = "main"
CAMINHO_NO_REPOSITORIO = "leitor_libras/dados/amostras.csv"
URL_AMOSTRAS = f"https://raw.githubusercontent.com/{REPOSITORIO}/{RAMO}/{CAMINHO_NO_REPOSITORIO}"

HOSTS_PERMITIDOS = {"raw.githubusercontent.com"}
LIMITE_BYTES = 100 * 1024 * 1024
ARQUIVO_NUVEM = config.PASTA_DADOS / "amostras_nuvem.csv"   # a cópia baixada
ARQUIVO_ETAG = config.PASTA_DADOS / "amostras_nuvem.etag"   # identifica a versão da cópia


class ErroNuvem(Exception):
    """Não deu para baixar ou o arquivo baixado não serve."""


def _conferir_url(url, hosts, exigir_https):
    partes = urlparse(url)
    if exigir_https and partes.scheme != "https":
        raise ErroNuvem("Só endereços https são aceitos.")
    if partes.hostname not in hosts:
        raise ErroNuvem(f"Servidor não permitido: {partes.hostname}")


def _ler_etag(arquivo_etag):
    try:
        return Path(arquivo_etag).read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def baixar_amostras(url=URL_AMOSTRAS, destino=ARQUIVO_NUVEM, arquivo_etag=ARQUIVO_ETAG,
                    timeout=20, limite=LIMITE_BYTES, hosts=HOSTS_PERMITIDOS, exigir_https=True):
    """Baixa o banco. Devolve (caminho, baixou_versao_nova).

    Se a cópia local já é a versão atual (o GitHub responde "304"), não baixa
    de novo. Levanta ErroNuvem em qualquer falha; a cópia antiga fica intacta.
    """
    _conferir_url(url, hosts, exigir_https)
    destino = Path(destino)
    cabecalhos = {"User-Agent": "leitor-libras"}
    etag = _ler_etag(arquivo_etag)
    if etag and destino.exists():
        cabecalhos["If-None-Match"] = etag

    pedido = urllib.request.Request(url, headers=cabecalhos)
    temporario = destino.with_suffix(".baixando")
    destino.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(pedido, timeout=timeout) as resposta:
            _conferir_url(resposta.geturl(), hosts, exigir_https)  # depois de redirecionamentos
            novo_etag = resposta.headers.get("ETag")
            tamanho = 0
            with open(temporario, "wb") as saida:
                while True:
                    pedaco = resposta.read(1024 * 256)
                    if not pedaco:
                        break
                    tamanho += len(pedaco)
                    if tamanho > limite:
                        raise ErroNuvem(f"O arquivo passa de {limite // (1024 * 1024)} MB; recusado.")
                    saida.write(pedaco)
    except urllib.error.HTTPError as erro:
        temporario.unlink(missing_ok=True)
        if erro.code == 304:
            return destino, False
        raise ErroNuvem(f"O GitHub respondeu {erro.code}.") from None
    except ErroNuvem:
        temporario.unlink(missing_ok=True)
        raise
    except (urllib.error.URLError, OSError, TimeoutError) as erro:
        temporario.unlink(missing_ok=True)
        raise ErroNuvem(f"Sem conexão com o GitHub ({getattr(erro, 'reason', erro)}).") from None

    try:
        dados._conferir_cabecalho(temporario)   # para o programa se o formato não bate
        if not dados.carregar_amostras(temporario):
            raise ErroNuvem("O arquivo baixado não tem nenhuma amostra válida.")
    except SystemExit:
        temporario.unlink(missing_ok=True)
        raise ErroNuvem("O arquivo baixado não está no formato esperado.") from None
    except ErroNuvem:
        temporario.unlink(missing_ok=True)
        raise

    os.replace(temporario, destino)
    if novo_etag:
        Path(arquivo_etag).write_text(novo_etag, encoding="utf-8")
    else:
        Path(arquivo_etag).unlink(missing_ok=True)
    return destino, True


def obter_banco(origem="nuvem", avisar=print, **opcoes):
    """Escolhe de onde o app lê as amostras. Devolve um dicionário:

        caminho     arquivo CSV a usar
        origem      texto para mostrar ("nuvem (GitHub)", "cópia da nuvem", "local")
        assinatura  identifica a versão dos dados (para saber se precisa retreinar)

    origem="nuvem": baixa do GitHub; sem internet usa a última cópia baixada;
    sem cópia nenhuma cai para o arquivo local.  origem="local": só o local.
    """
    if origem == "nuvem":
        try:
            caminho, mudou = baixar_amostras(**opcoes)
            etag = _ler_etag(opcoes.get("arquivo_etag", ARQUIVO_ETAG)) or f"tamanho:{caminho.stat().st_size}"
            avisar("Banco de amostras: baixado do GitHub." if mudou
                   else "Banco de amostras: a cópia da nuvem já está atualizada.")
            return {"caminho": caminho, "origem": "nuvem (GitHub)", "assinatura": f"nuvem:{etag}"}
        except ErroNuvem as erro:
            copia = Path(opcoes.get("destino", ARQUIVO_NUVEM))
            if copia.exists():
                avisar(f"Aviso: {erro} Usando a última cópia baixada da nuvem.")
                etag = _ler_etag(opcoes.get("arquivo_etag", ARQUIVO_ETAG)) or f"tamanho:{copia.stat().st_size}"
                return {"caminho": copia, "origem": "cópia da nuvem (sem conexão)", "assinatura": f"nuvem:{etag}"}
            avisar(f"Aviso: {erro} Não há cópia da nuvem; usando o banco local.")
    local = Path(config.ARQUIVO_AMOSTRAS)
    if not local.exists() or local.stat().st_size == 0:
        raise SystemExit(f"Não achei amostras: nem na nuvem nem em {local}.")
    estado = local.stat()
    return {"caminho": local, "origem": "local", "assinatura": f"local:{estado.st_size}:{estado.st_mtime_ns}"}
