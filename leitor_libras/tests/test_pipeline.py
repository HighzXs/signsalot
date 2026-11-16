"""Teste de ponta a ponta com dados sintéticos: salvar, ler, treinar, avaliar.

Confere o encanamento do projeto. NÃO mede a acurácia real (isso exige
gravações de pessoas de verdade).
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from libras import dados
from libras.avaliacao import (acuracia_por_letra, confusoes_mais_comuns,
                              salvar_matriz_confusao, validar_deixando_um_grupo_de_fora)
from libras.features import extrair_features
from libras.modelo import (carregar_modelo, criar_classificador, preparar_para_tempo_real,
                           salvar_modelo)
from tests.sintetico import criar_amostras

RAIZ = Path(__file__).resolve().parent.parent


def rodar(script, *argumentos):
    return subprocess.run([sys.executable, str(RAIZ / script), *map(str, argumentos)],
                          cwd=RAIZ, capture_output=True, text=True, encoding="utf-8", errors="replace")


class TesteDados(unittest.TestCase):
    def test_salvar_carregar_e_desfazer(self):
        amostras = criar_amostras(letras="AB", pessoas=("ana",), por_letra=5)
        with tempfile.TemporaryDirectory() as pasta:
            caminho = Path(pasta) / "sub" / "amostras.csv"
            dados.salvar_amostras(amostras[:6], caminho)
            dados.salvar_amostras(amostras[6:], caminho)   # acrescenta, não sobrescreve
            lidas = dados.carregar_amostras(caminho)
            self.assertEqual(len(lidas), 10)
            self.assertEqual([a.letra for a in lidas], [a.letra for a in amostras])
            np.testing.assert_allclose(lidas[3].pontos, amostras[3].pontos, atol=1e-6)

            self.assertEqual(dados.remover_ultimas(4, caminho), 4)
            self.assertEqual(len(dados.carregar_amostras(caminho)), 6)
            self.assertEqual(dados.remover_ultimas(99, caminho), 6)  # nunca apaga o cabeçalho
            self.assertEqual(dados.carregar_amostras(caminho), [])
            dados.salvar_amostras(amostras[:2], caminho)             # ainda dá para gravar depois
            self.assertEqual(len(dados.carregar_amostras(caminho)), 2)

    def test_linha_cortada_e_ignorada(self):
        amostras = criar_amostras(letras="A", pessoas=("ana",), por_letra=3)
        with tempfile.TemporaryDirectory() as pasta:
            caminho = Path(pasta) / "amostras.csv"
            dados.salvar_amostras(amostras, caminho)
            with open(caminho, "a", encoding="utf-8") as arquivo:
                arquivo.write("A,ana,s,c,direita,640,480,agora,0.1,0.2\n")
            self.assertEqual(len(dados.carregar_amostras(caminho)), 3)

    def test_arquivo_de_outro_formato_nao_e_tocado(self):
        with tempfile.TemporaryDirectory() as pasta:
            caminho = Path(pasta) / "amostras.csv"
            caminho.write_text("label,f_0,f_1\nA,1,2\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                dados.salvar_amostras(criar_amostras("A", ("ana",), 1), caminho)
            self.assertEqual(caminho.read_text(encoding="utf-8"), "label,f_0,f_1\nA,1,2\n")

    def test_limpar_nome(self):
        self.assertEqual(dados.limpar_nome("  Ana Lúcia "), "ana_lucia")
        self.assertEqual(dados.limpar_nome("JOÃO"), "joao")
        self.assertEqual(dados.limpar_nome(",;"), "desconhecido")


class TesteTreinoEAvaliacao(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.amostras = criar_amostras()
        cls.X, cls.y, cls.pessoas, cls.sessoes = dados.montar_matriz(cls.amostras)

    def test_matriz(self):
        self.assertEqual(self.X.shape, (6 * 3 * 30, 88))
        self.assertEqual(set(self.pessoas.tolist()), {"ana", "bia", "caio"})
        self.assertTrue(all("/" in sessao for sessao in self.sessoes.tolist()))

    def test_validacao_com_pessoa_de_fora(self):
        for tipo in ("rf", "mlp"):
            resultado = validar_deixando_um_grupo_de_fora(self.X, self.y, self.pessoas, tipo)
            self.assertEqual(set(resultado.por_grupo), {"ana", "bia", "caio"})
            self.assertEqual(len(resultado.y_real), len(self.y))
            self.assertGreater(resultado.media_entre_grupos, 0.9, tipo)

    def test_validacao_exige_dois_grupos(self):
        so_ana = self.pessoas == "ana"
        with self.assertRaises(ValueError):
            validar_deixando_um_grupo_de_fora(self.X[so_ana], self.y[so_ana], self.pessoas[so_ana])

    def test_relatorios(self):
        real = np.array(["A", "A", "B", "B", "B"])
        previsto = np.array(["A", "B", "B", "B", "A"])
        self.assertEqual(acuracia_por_letra(real, previsto), {"A": (1, 2), "B": (2, 3)})
        self.assertEqual(set(confusoes_mais_comuns(real, previsto)), {("A", "B", 1), ("B", "A", 1)})
        with tempfile.TemporaryDirectory() as pasta:
            caminho = salvar_matriz_confusao(real, previsto, Path(pasta) / "r" / "confusao.csv")
            linhas = caminho.read_text(encoding="utf-8").splitlines()
            self.assertEqual(linhas[1:], ["A,1,1", "B,1,2"])

    def test_salvar_carregar_e_prever(self):
        classificador = criar_classificador("rf")
        classificador.fit(self.X, self.y)
        with tempfile.TemporaryDirectory() as pasta:
            caminho = Path(pasta) / "modelo.joblib"
            salvar_modelo(caminho, classificador, {"tipo": "rf", "pessoas_treino": ["ana"]})
            carregado, info = carregar_modelo(caminho)
        carregado = preparar_para_tempo_real(carregado)
        self.assertEqual(info["pessoas_treino"], ["ana"])
        amostra = self.amostras[0]
        features = extrair_features(amostra.pontos, amostra.largura, amostra.altura, amostra.mao)
        probabilidades = carregado.predict_proba(features.reshape(1, -1))[0]
        self.assertEqual(carregado.classes_[int(np.argmax(probabilidades))], amostra.letra)

    def test_modelo_de_outra_versao_e_recusado(self):
        import joblib
        with tempfile.TemporaryDirectory() as pasta:
            caminho = Path(pasta) / "velho.joblib"
            joblib.dump({"classificador": None, "info": {"versao_features": -1}}, caminho)
            with self.assertRaises(SystemExit):
                carregar_modelo(caminho)


class TesteScripts(unittest.TestCase):
    """Roda treinar.py e avaliar.py de verdade, como o usuário rodaria."""

    def test_treinar_e_avaliar(self):
        with tempfile.TemporaryDirectory() as pasta:
            pasta = Path(pasta)
            csv_amostras, modelo = pasta / "amostras.csv", pasta / "modelo.joblib"
            dados.salvar_amostras(criar_amostras(), csv_amostras)

            # Rodízio de pessoas.
            saida = rodar("avaliar.py", "--dados", csv_amostras, "--saida", pasta / "confusao.csv")
            self.assertEqual(saida.returncode, 0, saida.stderr)
            self.assertIn("Média entre pessoas", saida.stdout)
            self.assertTrue((pasta / "confusao.csv").exists())

            # Treino reservando o caio para o teste final.
            saida = rodar("treinar.py", "--dados", csv_amostras, "--saida", modelo,
                          "--excluir-pessoas", "Caio")
            self.assertEqual(saida.returncode, 0, saida.stderr)
            self.assertTrue(modelo.exists())
            _, info = carregar_modelo(modelo)
            self.assertEqual(info["pessoas_treino"], ["ana", "bia"])
            self.assertEqual(info["validacao"], "pessoa_de_fora")

            # Teste final com quem ficou de fora: permitido.
            saida = rodar("avaliar.py", "--dados", csv_amostras, "--modelo", modelo,
                          "--pessoas-teste", "caio", "--saida", pasta / "c2.csv")
            self.assertEqual(saida.returncode, 0, saida.stderr)
            self.assertIn("Acurácia nas pessoas de teste", saida.stdout)

            # Teste final com quem estava no treino: recusado.
            saida = rodar("avaliar.py", "--dados", csv_amostras, "--modelo", modelo,
                          "--pessoas-teste", "ana", "--saida", pasta / "c3.csv")
            self.assertNotEqual(saida.returncode, 0)
            self.assertIn("no treino", saida.stderr)

    def test_uma_pessoa_so(self):
        with tempfile.TemporaryDirectory() as pasta:
            pasta = Path(pasta)
            csv_amostras = pasta / "amostras.csv"
            dados.salvar_amostras(criar_amostras(pessoas=("ana",)), csv_amostras)
            saida = rodar("avaliar.py", "--dados", csv_amostras)
            self.assertNotEqual(saida.returncode, 0)   # não inventa nota com 1 pessoa
            saida = rodar("treinar.py", "--dados", csv_amostras, "--saida", pasta / "m.joblib")
            self.assertEqual(saida.returncode, 0, saida.stderr)
            self.assertIn("Não dá para medir", saida.stdout)


if __name__ == "__main__":
    unittest.main()
