"""Confere se a normalização tira o que deve tirar e mantém o que deve manter."""

import unittest

import numpy as np

from libras.features import N_FEATURES, NOMES_FEATURES, extrair_features, normalizar_mao
from tests.sintetico import formato_base, para_mediapipe


class TesteFeatures(unittest.TestCase):
    def setUp(self):
        self.base = formato_base(1)
        self.referencia = extrair_features(para_mediapipe(self.base), 640, 480, "direita")

    def test_tamanho_do_vetor(self):
        self.assertEqual(N_FEATURES, 88)
        self.assertEqual(len(NOMES_FEATURES), 88)
        self.assertEqual(self.referencia.shape, (88,))
        self.assertTrue(np.all(np.isfinite(self.referencia)))

    def test_nao_depende_da_posicao_na_tela(self):
        outra = extrair_features(para_mediapipe(self.base, centro=(100.0, 400.0)), 640, 480, "direita")
        np.testing.assert_allclose(outra, self.referencia, atol=1e-5)

    def test_nao_depende_da_distancia_da_camera(self):
        for escala in (0.3, 2.5):
            outra = extrair_features(para_mediapipe(self.base, escala=escala), 640, 480, "direita")
            np.testing.assert_allclose(outra, self.referencia, atol=1e-5)

    def test_nao_depende_do_formato_da_imagem(self):
        # A mesma mão em 1280x720: sem converter para pixels ela ficaria achatada.
        outra = extrair_features(
            para_mediapipe(self.base, largura=1280, altura=720, centro=(640.0, 360.0)), 1280, 720, "direita")
        np.testing.assert_allclose(outra, self.referencia, atol=1e-5)

    def test_mao_esquerda_vira_direita(self):
        espelhada = self.base * np.array([-1.0, 1.0, 1.0])
        outra = extrair_features(para_mediapipe(espelhada), 640, 480, "esquerda")
        np.testing.assert_allclose(outra, self.referencia, atol=1e-5)
        # Sem informar o lado, a mão espelhada NÃO pode parecer igual.
        errada = extrair_features(para_mediapipe(espelhada), 640, 480, "direita")
        self.assertFalse(np.allclose(errada, self.referencia, atol=1e-3))

    def test_orientacao_e_mantida(self):
        # Girar a mão 90 graus muda as coordenadas (a orientação importa em
        # Libras), mas não muda distâncias nem dobras dos dedos.
        giro = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        girada = extrair_features(para_mediapipe(self.base @ giro.T), 640, 480, "direita")
        self.assertFalse(np.allclose(girada[:63], self.referencia[:63], atol=1e-3))
        np.testing.assert_allclose(girada[63:], self.referencia[63:], atol=1e-5)

    def test_pulso_na_origem_e_palma_com_tamanho_um(self):
        mao = normalizar_mao(para_mediapipe(self.base, escala=1.7), 640, 480, "direita")
        np.testing.assert_allclose(mao[0], 0.0, atol=1e-9)
        self.assertAlmostEqual(float(np.linalg.norm(mao[9])), 1.0, places=6)

    def test_mao_invalida_devolve_none(self):
        self.assertIsNone(extrair_features(np.full((21, 3), 0.5), 640, 480, "direita"))
        com_nan = para_mediapipe(self.base)
        com_nan[5, 0] = np.nan
        self.assertIsNone(extrair_features(com_nan, 640, 480, "direita"))


if __name__ == "__main__":
    unittest.main()
