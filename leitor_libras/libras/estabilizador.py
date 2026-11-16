"""Etapa 5 — decide quando uma letra "valeu" e monta o texto.

O classificador responde a cada frame (~20 a 30 vezes por segundo) e treme:
no caminho entre duas letras a mão passa por formatos que parecem outras
letras. Se cada resposta virasse texto, sairia "AAAAASSSEEBBB".

Regra usada: a letra só vale quando dominou o último ~1 segundo.

Este arquivo não usa câmera nem relógio próprio (o instante vem de fora).
Por quê: assim a lógica pode ser testada sem webcam.
"""

from collections import Counter, deque

from . import config


class EstabilizadorLetras:
    def __init__(self, tempo_estavel=config.TEMPO_ESTAVEL,
                 fracao_minima=config.FRACAO_ESTAVEL,
                 tempo_soltar=config.TEMPO_SOLTAR, minimo_frames=5):
        self.tempo_estavel = tempo_estavel
        self.fracao_minima = fracao_minima
        self.tempo_soltar = tempo_soltar
        self.minimo_frames = minimo_frames
        self.reiniciar()

    def reiniciar(self):
        """Esquece tudo o que foi observado."""
        self._janela = deque()    # (instante, letra ou None) do último intervalo
        self._inicio = None       # quando começamos a observar
        self._ultima_vez_bloqueada = 0.0
        self.bloqueada = None     # letra já aceita, esperando o usuário "soltar"
        self.candidata = None     # letra que está ganhando agora (para a tela)
        self.progresso = 0.0      # 0 a 1: quanto falta para aceitar (para a tela)

    def atualizar(self, letra, agora):
        """Informa a letra vista neste frame (ou None para "nada/não sei").

        agora: instante em segundos (use time.monotonic()).
        Devolve a letra no momento em que ela é aceita; senão devolve None.
        """
        if self._inicio is None:
            self._inicio = agora

        # Guarda só o que aconteceu no último intervalo (ex.: 1 segundo).
        self._janela.append((agora, letra))
        while self._janela[0][0] < agora - self.tempo_estavel:
            self._janela.popleft()

        # Uma letra aceita fica bloqueada enquanto a mão continuar nela.
        # Sem isso, segurar "A" por 3 segundos escreveria "AAA".
        # Ela só é liberada depois de sumir por um tempinho — uma tremida de
        # um frame não conta. Para letra dobrada ("RR"), o usuário desfaz a
        # mão por um instante e faz a letra de novo.
        if self.bloqueada is not None:
            if letra == self.bloqueada:
                self._ultima_vez_bloqueada = agora
            elif agora - self._ultima_vez_bloqueada >= self.tempo_soltar:
                self.bloqueada = None

        contagem = Counter(vista for _, vista in self._janela if vista is not None)
        if not contagem:
            self.candidata, self.progresso = None, 0.0
            return None

        self.candidata, votos = contagem.most_common(1)[0]
        fracao = votos / len(self._janela)  # frames sem mão também contam contra

        if self.candidata == self.bloqueada:
            self.progresso = 1.0
            return None

        # No começo ainda não observamos um intervalo inteiro: não dá para
        # dizer que a letra ficou estável por todo esse tempo.
        observado = agora - self._inicio
        self.progresso = min(1.0, fracao / self.fracao_minima) * min(1.0, observado / self.tempo_estavel)

        estavel = (
            observado >= self.tempo_estavel
            and len(self._janela) >= self.minimo_frames
            and fracao >= self.fracao_minima
            and letra == self.candidata  # só aceita com a letra visível agora
        )
        if not estavel:
            return None

        self.bloqueada = self.candidata
        self._ultima_vez_bloqueada = agora
        self.progresso = 1.0
        return self.candidata


class MontadorTexto:
    """Junta as letras aceitas em palavras."""

    def __init__(self):
        self.texto = ""

    def adicionar_letra(self, letra):
        self.texto += letra

    def espaco(self):
        """Fecha a palavra atual (não cria espaço duplo nem espaço no início)."""
        if self.texto and not self.texto.endswith(" "):
            self.texto += " "

    def substituir_palavra_atual(self, palavra):
        """Troca a palavra em andamento por `palavra` inteira e fecha com espaço
        (usado ao aceitar uma sugestão do motor de linguagem)."""
        partes = self.texto.split(" ")
        partes[-1] = palavra
        self.texto = " ".join(partes) + " "

    def apagar(self):
        self.texto = self.texto[:-1]

    def limpar(self):
        self.texto = ""

    @property
    def palavra_atual(self):
        return self.texto.split(" ")[-1]
