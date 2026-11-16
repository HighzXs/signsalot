"""Testa a fase 2 (movimento) com trajetórias sintéticas."""

import tempfile
import unittest
from collections import namedtuple
from pathlib import Path

import numpy as np

from libras import sequencias
from tests.sintetico import criar_fluxo, criar_sequencia

try:
    import torch  # noqa: F401
    TEM_TORCH = True
except ImportError:
    TEM_TORCH = False

MaoFalsa = namedtuple("MaoFalsa", "pontos lado largura altura")


class TesteFeaturesDeSequencia(unittest.TestCase):
    def test_reamostrar_interpola_pelo_tempo(self):
        tempos = np.array([0.0, 0.1, 0.5, 1.0])
        valores = tempos[:, None] * np.array([[2.0, -1.0]])   # linhas retas no tempo
        saida = sequencias.reamostrar(tempos, valores, n_passos=11)
        np.testing.assert_allclose(saida[:, 0], np.linspace(0.0, 2.0, 11), atol=1e-9)
        np.testing.assert_allclose(saida[:, 1], np.linspace(0.0, -1.0, 11), atol=1e-9)

    def test_reamostrar_com_duracao_fixa(self):
        # Gravação de 1 s numa grade de 2 s: a 1ª metade repete o 1º frame
        # (mão parada) e a escala de tempo não é esticada.
        tempos = np.array([0.0, 0.5, 1.0])
        valores = np.array([[10.0], [15.0], [20.0]])
        saida = sequencias.reamostrar(tempos, valores, n_passos=5, duracao=2.0)
        np.testing.assert_allclose(saida[:, 0], [10.0, 10.0, 10.0, 15.0, 20.0], atol=1e-9)

    def test_forma_e_invariancias(self):
        gerador = np.random.default_rng(0)
        tempos, pontos = criar_sequencia("Z", gerador)
        features = sequencias.features_da_sequencia(tempos, pontos, 640, 480, "direita")
        self.assertEqual(features.shape, (sequencias.N_PASSOS, sequencias.N_FEATURES_PASSO))
        self.assertTrue(np.all(np.isfinite(features)))

        # Mesma sequência em outro lugar da tela: nada muda.
        deslocada = pontos + np.array([0.1, -0.05, 0.0])
        np.testing.assert_allclose(
            sequencias.features_da_sequencia(tempos, deslocada, 640, 480, "direita"), features, atol=1e-4)

        # Mão esquerda espelhada = mão direita.
        espelhada = pontos * np.array([-1.0, 1.0, 1.0]) + np.array([1.0, 0.0, 0.0])
        np.testing.assert_allclose(
            sequencias.features_da_sequencia(tempos, espelhada, 640, 480, "esquerda"), features, atol=1e-4)

    def test_movimento_medido_em_tamanhos_de_mao(self):
        gerador = np.random.default_rng(1)
        parado = sequencias.features_da_sequencia(*criar_sequencia("NADA", gerador), 640, 480, "direita")
        zigue = sequencias.features_da_sequencia(*criar_sequencia("Z", gerador), 640, 480, "direita")
        self.assertLess(sequencias.amplitude_do_movimento(parado), 0.3)
        # O Z sintético ocupa 2 x 2 tamanhos de mão: diagonal ~2,8.
        self.assertAlmostEqual(sequencias.amplitude_do_movimento(zigue), 2.83, delta=0.4)

    def test_deslocar_no_tempo(self):
        features = np.arange(30 * 65, dtype=np.float32).reshape(30, 65)
        features[0, -2:] = 0.0
        self.assertIs(sequencias.deslocar_no_tempo(features, 0), features)

        atrasada = sequencias.deslocar_no_tempo(features, 3)
        np.testing.assert_array_equal(atrasada[3:], features[:-3])
        np.testing.assert_array_equal(atrasada[:3], np.repeat(features[:1], 3, axis=0))

        adiantada = sequencias.deslocar_no_tempo(features, -3)
        np.testing.assert_array_equal(adiantada[1:-3], features[4:])
        np.testing.assert_array_equal(adiantada[-3:, :-2], np.repeat(features[-1:, :-2], 3, axis=0))
        np.testing.assert_array_equal(adiantada[-3:, -2:], 0.0)   # mão parada no fim
        np.testing.assert_array_equal(adiantada[0, -2:], 0.0)

    def test_sequencia_curta_devolve_none(self):
        tempos, pontos = criar_sequencia("J", np.random.default_rng(2), n_frames=6)
        self.assertIsNone(sequencias.features_da_sequencia(tempos, pontos, 640, 480, "direita"))

    def test_salvar_e_carregar(self):
        gerador = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as pasta:
            for sinal in ("J", "Z", "Z"):
                tempos, pontos = criar_sequencia(sinal, gerador)
                sequencias.salvar_sequencia(sinal, "ana", "s1", "sintetico", "direita",
                                            640, 480, tempos, pontos, pasta)
            self.assertEqual(sequencias.contar_sequencias(pasta), {"J": 1, "Z": 2})
            X, y, pessoas = sequencias.carregar_sequencias(pasta)
            self.assertEqual(X.shape, (3, sequencias.N_PASSOS, sequencias.N_FEATURES_PASSO))
            self.assertEqual(sorted(y.tolist()), ["J", "Z", "Z"])
            self.assertEqual(set(pessoas.tolist()), {"ana"})


@unittest.skipUnless(TEM_TORCH, "PyTorch não instalado (só é necessário na fase 2)")
class TesteRedeDeMovimento(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from libras import rede_movimento
        cls.rede_movimento = rede_movimento
        gerador = np.random.default_rng(4)
        cls.classes = ["J", "NADA", "Z"]
        X, y = [], []
        for indice, sinal in enumerate(cls.classes):
            for _ in range(40):
                X.append(sequencias.features_da_sequencia(*criar_sequencia(sinal, gerador), 640, 480, "direita"))
                y.append(indice)
        cls.X, cls.y = np.stack(X), np.array(y)
        cls.rede, cls.media, cls.desvio = rede_movimento.treinar_rede(cls.X, cls.y, 3, epocas=30)

    def test_rede_aprende_as_trajetorias(self):
        gerador = np.random.default_rng(99)   # sequências novas, não usadas no treino
        acertos = 0
        for indice, sinal in enumerate(self.classes):
            for _ in range(20):
                features = sequencias.features_da_sequencia(*criar_sequencia(sinal, gerador), 640, 480, "direita")
                probabilidades = self.rede_movimento.prever_proba(self.rede, self.media, self.desvio, features[None])
                acertos += int(probabilidades.argmax() == indice)
        self.assertGreaterEqual(acertos / 60, 0.9)

    def test_salvar_carregar_e_reconhecer_em_tempo_real(self):
        with tempfile.TemporaryDirectory() as pasta:
            caminho = Path(pasta) / "movimento.pt"
            self.rede_movimento.salvar_rede(caminho, self.rede, self.classes, self.media, self.desvio)
            _, classes, _, _ = self.rede_movimento.carregar_rede(caminho)
            self.assertEqual(classes, self.classes)
            reconhecedor = sequencias.ReconhecedorMovimento(caminho)

        gerador = np.random.default_rng(5)

        def transmitir(sinal, inicio):
            """Manda o fluxo frame a frame, como a webcam faria:
            mão parada, o gesto uma vez, mão parada."""
            reconhecedor.reiniciar()
            aceitos = []
            tempos, pontos = criar_fluxo(sinal, gerador)
            for t, p in zip(tempos, pontos):
                aceito = reconhecedor.atualizar(MaoFalsa(p, "direita", 640, 480), inicio + t)
                if aceito:
                    aceitos.append(aceito)
            return aceitos

        self.assertEqual(transmitir("NADA", 0.0), [])        # mão parada: nada
        self.assertEqual(transmitir("Z", 100.0), ["Z"])      # um Z: aceito exatamente uma vez
        self.assertEqual(transmitir("J", 200.0), ["J"])


if __name__ == "__main__":
    unittest.main()
