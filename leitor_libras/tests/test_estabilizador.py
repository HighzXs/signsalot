"""Testa a regra "só aceita a letra estável por ~1 segundo" sem usar câmera."""

import unittest

from libras.estabilizador import EstabilizadorLetras, MontadorTexto

FPS = 30


def simular(estabilizador, roteiro, inicio=0.0):
    """roteiro: lista de (letra ou None, duração em segundos).
    Devolve (lista de (instante, letra aceita), instante final)."""
    aceitas = []
    frame = 0
    for letra, duracao in roteiro:
        for _ in range(int(round(duracao * FPS))):
            agora = inicio + frame / FPS
            aceita = estabilizador.atualizar(letra, agora)
            if aceita is not None:
                aceitas.append((agora, aceita))
            frame += 1
    return aceitas, inicio + frame / FPS


class TesteEstabilizador(unittest.TestCase):
    def test_aceita_depois_de_cerca_de_um_segundo(self):
        aceitas, _ = simular(EstabilizadorLetras(), [(None, 1.0), ("A", 1.5)])
        self.assertEqual([letra for _, letra in aceitas], ["A"])
        tempo_segurando = aceitas[0][0] - 1.0
        self.assertGreaterEqual(tempo_segurando, 0.85)
        self.assertLessEqual(tempo_segurando, 1.05)

    def test_nao_aceita_antes_de_observar_um_segundo(self):
        # Programa acabou de abrir com a mão já na letra: espera 1 s inteiro.
        aceitas, _ = simular(EstabilizadorLetras(), [("A", 0.9)])
        self.assertEqual(aceitas, [])

    def test_segurar_nao_repete_a_letra(self):
        aceitas, _ = simular(EstabilizadorLetras(), [("A", 6.0)])
        self.assertEqual([letra for _, letra in aceitas], ["A"])

    def test_tremida_curta_nao_repete_a_letra(self):
        roteiro = [("A", 2.0), ("B", 2 / FPS), ("A", 2.0), (None, 3 / FPS), ("A", 2.0)]
        aceitas, _ = simular(EstabilizadorLetras(), roteiro)
        self.assertEqual([letra for _, letra in aceitas], ["A"])

    def test_letra_dobrada_depois_de_soltar(self):
        aceitas, _ = simular(EstabilizadorLetras(), [("R", 1.5), (None, 0.6), ("R", 1.5)])
        self.assertEqual([letra for _, letra in aceitas], ["R", "R"])

    def test_passagem_rapida_por_outra_letra_nao_conta(self):
        aceitas, _ = simular(EstabilizadorLetras(), [("A", 1.5), ("S", 0.3), ("B", 1.5)])
        self.assertEqual([letra for _, letra in aceitas], ["A", "B"])

    def test_predicao_alternando_nao_e_aceita(self):
        estabilizador = EstabilizadorLetras()
        aceitas = []
        for frame in range(FPS * 4):
            letra = "M" if frame % 2 == 0 else "N"
            aceita = estabilizador.atualizar(letra, frame / FPS)
            if aceita:
                aceitas.append(aceita)
        self.assertEqual(aceitas, [])

    def test_sem_mao_nao_aceita_nada(self):
        aceitas, _ = simular(EstabilizadorLetras(), [(None, 5.0)])
        self.assertEqual(aceitas, [])

    def test_funciona_com_camera_lenta(self):
        # 10 quadros por segundo: a regra é por tempo, não por número de frames.
        estabilizador = EstabilizadorLetras()
        aceitas = [estabilizador.atualizar("A", frame / 10) for frame in range(30)]
        self.assertEqual([a for a in aceitas if a], ["A"])

    def test_palavra_inteira(self):
        estabilizador, texto = EstabilizadorLetras(), MontadorTexto()
        roteiro = [(None, 1.0), ("O", 1.3), ("S", 0.2), ("L", 1.3), ("A", 1.3)]
        aceitas, _ = simular(estabilizador, roteiro)
        for _, letra in aceitas:
            texto.adicionar_letra(letra)
        self.assertEqual(texto.texto, "OLA")

    def test_reiniciar_esquece_tudo(self):
        estabilizador = EstabilizadorLetras()
        _, fim = simular(estabilizador, [("A", 0.8)])
        estabilizador.reiniciar()
        aceitas, _ = simular(estabilizador, [("A", 0.8)], inicio=fim)
        self.assertEqual(aceitas, [])


class TesteMontadorTexto(unittest.TestCase):
    def test_montagem(self):
        texto = MontadorTexto()
        texto.espaco()                      # espaço no início é ignorado
        for letra in "OI":
            texto.adicionar_letra(letra)
        texto.espaco()
        texto.espaco()                      # espaço duplo é ignorado
        texto.adicionar_letra("A")
        self.assertEqual(texto.texto, "OI A")
        self.assertEqual(texto.palavra_atual, "A")
        texto.apagar()
        self.assertEqual(texto.texto, "OI ")
        texto.limpar()
        self.assertEqual(texto.texto, "")
        texto.apagar()                      # apagar no vazio não dá erro
        self.assertEqual(texto.texto, "")


if __name__ == "__main__":
    unittest.main()
