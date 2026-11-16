"""Testa o download do banco de amostras com um servidor local de mentira.

Nada aqui usa a internet: o "GitHub" é um servidor em 127.0.0.1 que entende
ETag (resposta 304), para conferir cópia, atualização, recusa de arquivo ruim e
o plano B sem conexão.
"""

import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from libras import dados
from libras.nuvem import ErroNuvem, baixar_amostras, obter_banco
from tests.sintetico import criar_amostras


def _csv_de_amostras(pasta, nome, **opcoes):
    caminho = Path(pasta) / nome
    dados.salvar_amostras(criar_amostras(**opcoes), caminho)
    return caminho.read_bytes()


class _Github(BaseHTTPRequestHandler):
    conteudo = b""
    versao = "v1"
    pedidos = []

    def log_message(self, *_):
        pass

    def do_GET(self):
        type(self).pedidos.append(self.headers.get("If-None-Match"))
        if self.path == "/ruim":
            corpo, etag = b"isto,nao,e,o,banco\n1,2,3\n", '"ruim"'
        else:
            corpo, etag = type(self).conteudo, f'"{type(self).versao}"'
        if self.headers.get("If-None-Match") == etag:
            self.send_response(304)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("ETag", etag)
        self.send_header("Content-Length", str(len(corpo)))
        self.end_headers()
        self.wfile.write(corpo)


class TesteNuvem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pasta = tempfile.TemporaryDirectory()
        _Github.conteudo = _csv_de_amostras(cls.pasta.name, "origem.csv", letras="ABC", por_letra=10)
        cls.servidor = ThreadingHTTPServer(("127.0.0.1", 0), _Github)
        threading.Thread(target=cls.servidor.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.servidor.server_address[1]}/amostras.csv"

    @classmethod
    def tearDownClass(cls):
        cls.servidor.shutdown()
        cls.servidor.server_close()
        cls.pasta.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.destino = Path(self.tmp.name) / "amostras_nuvem.csv"
        self.etag = Path(self.tmp.name) / "amostras_nuvem.etag"
        _Github.versao, _Github.pedidos = "v1", []
        self.opcoes = dict(destino=self.destino, arquivo_etag=self.etag,
                           hosts={"127.0.0.1"}, exigir_https=False)

    def tearDown(self):
        self.tmp.cleanup()

    def baixar(self, url=None):
        return baixar_amostras(url or self.url, **self.opcoes)

    def test_baixa_e_a_copia_serve(self):
        caminho, novo = self.baixar()
        self.assertTrue(novo)
        self.assertEqual(len(dados.carregar_amostras(caminho)), 90)
        self.assertEqual(self.etag.read_text(), '"v1"')

    def test_segunda_vez_nao_baixa_de_novo(self):
        self.baixar()
        _, novo = self.baixar()
        self.assertFalse(novo)
        self.assertEqual(_Github.pedidos[-1], '"v1"')   # mandou o ETag da cópia

    def test_versao_nova_substitui_a_copia(self):
        self.baixar()
        _Github.versao = "v2"
        _, novo = self.baixar()
        self.assertTrue(novo)
        self.assertEqual(self.etag.read_text(), '"v2"')

    def test_arquivo_com_formato_errado_e_recusado_e_a_copia_fica(self):
        self.baixar()
        antes = self.destino.read_bytes()
        with self.assertRaises(ErroNuvem):
            self.baixar(self.url.replace("/amostras.csv", "/ruim"))
        self.assertEqual(self.destino.read_bytes(), antes)
        self.assertFalse(self.destino.with_suffix(".baixando").exists())

    def test_limite_de_tamanho(self):
        with self.assertRaises(ErroNuvem):
            baixar_amostras(self.url, limite=100, **self.opcoes)
        self.assertFalse(self.destino.exists())

    def test_so_aceita_https_e_o_servidor_do_github(self):
        with self.assertRaises(ErroNuvem):
            baixar_amostras("http://raw.githubusercontent.com/x/y/main/a.csv", destino=self.destino,
                            arquivo_etag=self.etag)
        with self.assertRaises(ErroNuvem):
            baixar_amostras("https://exemplo.com/amostras.csv", destino=self.destino,
                            arquivo_etag=self.etag)

    def test_sem_conexao_usa_a_ultima_copia(self):
        self.baixar()
        porta_sem_servidor = "http://127.0.0.1:9/amostras.csv"   # nada escuta aqui
        banco = obter_banco("nuvem", avisar=lambda *_: None, url=porta_sem_servidor, **self.opcoes)
        self.assertEqual(banco["caminho"], self.destino)
        self.assertIn("sem conexão", banco["origem"])
        self.assertEqual(banco["assinatura"], 'nuvem:"v1"')

    def test_obter_banco_da_nuvem(self):
        banco = obter_banco("nuvem", avisar=lambda *_: None, url=self.url, **self.opcoes)
        self.assertEqual(banco["origem"], "nuvem (GitHub)")
        self.assertEqual(banco["assinatura"], 'nuvem:"v1"')


if __name__ == "__main__":
    unittest.main()
