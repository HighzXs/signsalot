"""Confere se o MediaPipe instalado funciona com o nosso detector.

Não usa webcam: só verifica que o modelo carrega e que uma imagem vazia não
"inventa" uma mão. Detecção de mãos reais só dá para conferir na câmera.
"""

import unittest

import numpy as np

from libras import config


@unittest.skipUnless(config.ARQUIVO_MODELO_MAO.exists(),
                     "modelos/hand_landmarker.task ausente (é baixado no primeiro uso)")
class TesteDetector(unittest.TestCase):
    def test_imagem_vazia_nao_tem_mao(self):
        from libras.detector import DetectorMaos
        with DetectorMaos() as detector:
            for _ in range(3):   # vários frames: confere o relógio do modo VIDEO
                self.assertEqual(detector.detectar(np.zeros((480, 640, 3), dtype=np.uint8)), [])


if __name__ == "__main__":
    unittest.main()
