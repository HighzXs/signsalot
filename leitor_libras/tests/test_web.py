"""Testa o servidor local da tela web com um leitor de mentira (sem câmera, sem modelo)."""

import http.client
import json
import unittest

from libras.web import Servidor


class LeitorFalso:
    letras_modelo = ["A", "B"]
    rodando = False

    def __init__(self):
        self.comandos = []

    def estado(self):
        return {"rodando": False, "letras_modelo": self.letras_modelo, "texto": ""}

    def parar(self):
        self.comandos.append("parar")

    def espaco(self):
        self.comandos.append("espaco")

    def iniciar(self, criar_fonte, criar_detector, ao_abrir=None):
        self.comandos.append("iniciar")

    def ultimo_jpeg(self, depois_de=-1, espera=1.0):
        return 0, None


class TesteServidor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.leitor = LeitorFalso()
        cls.servidor = Servidor(cls.leitor, camera=0,
                                listar=lambda em_uso=None: [{"indice": 0, "nome": "Câmera 0"},
                                                            {"indice": 2, "nome": "Câmera 2"}])
        cls.servidor.iniciar()

    @classmethod
    def tearDownClass(cls):
        cls.servidor.fechar()

    def pedir(self, metodo, caminho, corpo=None, cabecalhos=None):
        conexao = http.client.HTTPConnection("127.0.0.1", self.servidor.porta, timeout=5)
        conexao.request(metodo, caminho, body=corpo, headers=cabecalhos or {})
        resposta = conexao.getresponse()
        dados = resposta.read()
        conexao.close()
        return resposta.status, dados

    def test_paginas_e_estado(self):
        self.assertEqual(self.pedir("GET", "/")[0], 200)
        self.assertEqual(self.pedir("GET", "/leitor")[0], 200)
        status, dados = self.pedir("GET", "/api/estado")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(dados)["letras_modelo"], ["A", "B"])

    def test_nao_sai_da_pasta_ui(self):
        self.assertEqual(self.pedir("GET", "/../app.py")[0], 404)
        self.assertEqual(self.pedir("GET", "/..%2fapp.py")[0], 404)
        self.assertEqual(self.pedir("GET", "/nao_existe.js")[0], 404)

    def test_host_estranho_e_recusado(self):
        status, _ = self.pedir("GET", "/api/estado", cabecalhos={"Host": "exemplo.com"})
        self.assertEqual(status, 403)

    def test_comando_exige_cabecalho_proprio(self):
        corpo = json.dumps({"acao": "espaco"})
        self.assertEqual(self.pedir("POST", "/api/acao", corpo)[0], 403)
        self.assertEqual(self.leitor.comandos, [])
        status, _ = self.pedir("POST", "/api/acao", corpo, {"X-Leitor": "1", "Content-Type": "application/json"})
        self.assertEqual(status, 200)
        self.assertEqual(self.leitor.comandos, ["espaco"])

    def test_lista_de_cameras(self):
        import time
        self.pedir("GET", "/api/cameras")            # dispara a procura (numa thread)
        for _ in range(50):
            status, dados = self.pedir("GET", "/api/cameras")
            lista = json.loads(dados)
            if not lista["procurando"]:
                break
            time.sleep(0.05)
        self.assertEqual(status, 200)
        self.assertEqual([c["indice"] for c in lista["cameras"]], [0, 2])

    def test_trocar_de_camera(self):
        cab = {"X-Leitor": "1"}
        self.leitor.comandos.clear()
        status, _ = self.pedir("POST", "/api/acao", json.dumps({"acao": "camera", "indice": 2}), cab)
        self.assertEqual(status, 200)
        self.assertEqual(self.leitor.comandos, ["parar", "iniciar"])
        self.assertEqual(self.servidor.camera, 2)
        # número fora da faixa é recusado e não mexe em nada
        self.leitor.comandos.clear()
        self.assertEqual(self.pedir("POST", "/api/acao", json.dumps({"acao": "camera", "indice": 99}), cab)[0], 400)
        self.assertEqual(self.leitor.comandos, [])

    def test_comando_desconhecido_e_json_ruim(self):
        cab = {"X-Leitor": "1"}
        self.assertEqual(self.pedir("POST", "/api/acao", json.dumps({"acao": "apagar_tudo"}), cab)[0], 400)
        self.assertEqual(self.pedir("POST", "/api/acao", "isto não é json", cab)[0], 400)


if __name__ == "__main__":
    unittest.main()
