"""Testa o motor de linguagem com um vocabulário minúsculo, sem câmera.

O vocabulário de teste é pequeno de propósito: dá para conferir à mão cada
número. O arquivo real (modelos/lm_ptbr.json) só entra num teste de fumaça.
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from libras import config
from libras.estabilizador import MontadorTexto
from libras.linguagem import ModeloLinguagem, MotorLinguagem, contexto_do_texto, sem_acento

CLASSES = [chr(65 + i) for i in range(26)]

# ordem alfabética: amar, amigo, amor, bom, dia   (índices 0..4)
VOCAB = {
    "v": [["amar", "AMAR", 50], ["amigo", "amigo", 60], ["amor", "amor", 100],
          ["bom", "bom", 80], ["dia", "dia", 70]],
    "b": {"3": [4, 40]},   # depois de "bom" vem "dia" em 40 de 80 vezes
}


def vetor(**probs):
    """Probabilidades da câmera; o que sobra é dividido igualmente."""
    p = np.zeros(26)
    for letra, valor in probs.items():
        p[ord(letra) - 65] = valor
    p[p == 0] = (1.0 - p.sum()) / (26 - len(probs))
    return p


class TesteLinguagem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pasta = tempfile.TemporaryDirectory()
        caminho = Path(cls.pasta.name) / "lm.json"
        caminho.write_text(json.dumps(VOCAB), encoding="utf-8")
        cls.modelo = ModeloLinguagem(caminho)

    @classmethod
    def tearDownClass(cls):
        cls.pasta.cleanup()

    def motor(self):
        return MotorLinguagem(self.modelo, CLASSES)

    def test_contexto_do_texto(self):
        self.assertEqual(contexto_do_texto("EU AMO VO"), ("VO", "AMO"))
        self.assertEqual(contexto_do_texto("EU "), ("", "EU"))
        self.assertEqual(contexto_do_texto(""), ("", ""))

    def test_sem_acento(self):
        self.assertEqual(sem_acento("AMANHÃ"), "AMANHA")

    def test_idioma_desempata_para_a_letra_valida(self):
        letra, confianca, da_camera, apoiada = self.motor().ajustar(vetor(O=0.45, U=0.45), "AM")
        self.assertEqual(letra, "O")
        self.assertTrue(apoiada)
        self.assertGreater(confianca, 0.5)

    def test_camera_pouco_confiante_perde_para_letra_valida(self):
        letra, *_ = self.motor().ajustar(vetor(Z=0.50, O=0.40), "AM")
        self.assertEqual(letra, "O")

    def test_camera_muito_confiante_vence_a_penalidade(self):
        letra, _, da_camera, apoiada = self.motor().ajustar(vetor(Z=0.90, O=0.05), "AM")
        self.assertEqual(letra, "Z")
        self.assertEqual(da_camera, "Z")
        self.assertTrue(apoiada)

    def test_prefixo_fora_do_dicionario_nao_penaliza(self):
        self.assertTrue(np.all(self.modelo.multiplicador("qzk", None) == 1.0))
        letra, *_ = self.motor().ajustar(vetor(Z=0.50, O=0.40), "QZK")
        self.assertEqual(letra, "Z")

    def test_inicio_de_palavra_so_tem_bonus(self):
        self.assertTrue(np.all(self.modelo.multiplicador("", None) >= 1.0))

    def test_penalidade_nunca_zera(self):
        mult = self.modelo.multiplicador("am", None)
        self.assertGreater(mult.min(), 0.0)
        self.assertAlmostEqual(mult[ord("Z") - 65], config.PENALIDADE_INVALIDA)

    def test_piso_da_camera_impede_letra_inventada(self):
        # Z .15, O .10, I .10: o idioma favorece O, mas a câmera deu só 10%.
        _, _, _, apoiada = self.motor().ajustar(vetor(Z=0.15, O=0.10, I=0.10), "AM")
        self.assertFalse(apoiada)

    def test_bigrama_da_palavra_anterior(self):
        mult = self.modelo.multiplicador("", self.modelo.indice_palavra("bom"))
        self.assertEqual(int(np.argmax(mult)), ord("D") - 65)

    def test_sugestoes_por_prefixo_e_por_contexto(self):
        motor = self.motor()
        motor.atualizar_contexto("AM")
        self.assertEqual(motor.sugestoes[0], "AMOR")
        self.assertEqual(set(motor.sugestoes), {"AMOR", "AMIGO", "AMAR"})
        motor.atualizar_contexto("BOM ")
        self.assertEqual(motor.sugestoes, ["DIA"])

    def test_parametros_podem_ser_trocados(self):
        modelo = ModeloLinguagem(Path(self.pasta.name) / "lm.json", penalidade=1.0, bonus_max=0.0)
        self.assertTrue(np.all(modelo.multiplicador("am", None) == 1.0))

    def test_classes_que_nao_sao_letras_ficam_com_peso_1(self):
        motor = MotorLinguagem(self.modelo, ["O", "U", "7"])
        motor.atualizar_contexto("AM")
        self.assertEqual(motor._mult[2], 1.0)
        self.assertGreater(motor._mult[0], motor._mult[1])

    def test_substituir_palavra_atual(self):
        texto = MontadorTexto()
        for letra in "EU AM":
            texto.adicionar_letra(letra)
        texto.substituir_palavra_atual("AMOR")
        self.assertEqual(texto.texto, "EU AMOR ")


class TesteModeloReal(unittest.TestCase):
    """Teste de fumaça com o arquivo de verdade (pula se ele não existir)."""

    def test_carrega_e_sugere(self):
        if not config.ARQUIVO_LINGUAGEM.exists():
            self.skipTest("modelos/lm_ptbr.json não existe")
        modelo = ModeloLinguagem(config.ARQUIVO_LINGUAGEM)
        motor = MotorLinguagem(modelo, CLASSES)
        motor.atualizar_contexto("AM")
        self.assertTrue(any(p in motor.sugestoes for p in ("AMOR", "AMIGO", "AMO")))
        letra, *_ = motor.ajustar(vetor(O=0.40, U=0.40), "AM")
        self.assertEqual(letra, "O")


if __name__ == "__main__":
    unittest.main()
