"""O leitor em tempo real, sem janela nenhuma: câmera -> letra -> texto.

Tudo o que o `reconhecer.py` (janela do OpenCV) e o `app.py` (tela web) têm em
comum fica aqui, num lugar só: assim as duas telas não podem decidir a letra de
jeitos diferentes. Este arquivo não desenha nada e não sabe o que é HTML.

Fluxo de um frame:
    imagem -> DetectorMaos -> features -> classificador -> motor de linguagem
           -> estabilizador (regra de 1 s) -> texto
"""

import threading
import time
from pathlib import Path

import cv2
import numpy as np

from . import config, desenho
from .camera import abrir_camera
from .detector import DetectorMaos
from .estabilizador import EstabilizadorLetras, MontadorTexto
from .features import extrair_features
from .linguagem import ModeloLinguagem, MotorLinguagem
from .modelo import carregar_modelo, preparar_para_tempo_real


# ---------------------------------------------------------------------------
# Peças compartilhadas com o reconhecer.py
# ---------------------------------------------------------------------------
def carregar_movimento(caminho):
    """Carrega o modelo de J/Z se ele existir. Sem ele, só letras paradas."""
    if not Path(caminho).exists():
        return None
    try:
        from libras.sequencias import ReconhecedorMovimento
        return ReconhecedorMovimento(caminho)
    except ImportError:
        print("Aviso: achei o modelo de movimento, mas o PyTorch não está instalado. "
              "Seguindo só com as letras paradas.")
        return None


def carregar_linguagem(caminho, classes):
    """Carrega o motor de linguagem se o arquivo existir. Sem ele, só a câmera."""
    if not Path(caminho).exists():
        print(f"Aviso: {caminho} não existe; rodando sem motor de linguagem "
              "(gere com gerar_modelo_linguagem.py).")
        return None
    return MotorLinguagem(ModeloLinguagem(caminho), classes)


def classificar(classificador, mao, lado, confianca_minima, motor=None, texto=""):
    """Devolve (letra_vista, confianca, letra_valida, letra_da_camera).

    letra_valida é None quando o modelo não tem certeza suficiente.
    Com `motor`, a letra é a escolhida depois de ponderar pelo idioma;
    letra_da_camera é a que a câmera sozinha escolheria.
    """
    features = extrair_features(mao.pontos, mao.largura, mao.altura, lado)
    if features is None:
        return None, 0.0, None, None
    probabilidades = classificador.predict_proba(features.reshape(1, -1))[0]
    melhor = int(np.argmax(probabilidades))
    letra_camera = str(classificador.classes_[melhor])
    if motor is not None:
        letra, confianca, letra_camera, apoiada = motor.ajustar(probabilidades, texto)
        if not apoiada:
            confianca = 0.0
    else:
        letra = letra_camera
        confianca = float(probabilidades[melhor])
    # Abaixo do limiar preferimos dizer "não sei" a chutar: um chute errado
    # vira letra errada no texto.
    return letra, confianca, (letra if confianca >= confianca_minima else None), letra_camera


# ---------------------------------------------------------------------------
# De onde vêm as imagens
# ---------------------------------------------------------------------------
class FonteCamera:
    """A webcam. A imagem é espelhada, igual à captura: o modelo precisa ver no
    uso o mesmo tipo de imagem que viu no treino."""

    espelhar = True
    nome = "câmera"

    def __init__(self, indice=0):
        self.indice = indice
        try:
            self._camera = abrir_camera(indice)
        except SystemExit as erro:  # abrir_camera avisa parando o programa
            raise RuntimeError(str(erro)) from None
        self.nome = f"câmera {indice}"

    def ler(self):
        ok, frame = self._camera.read()
        return frame if ok else None

    def fechar(self):
        self._camera.release()


class FonteImagens:
    """Modo demonstração, sem câmera: usa fotos do dataset público (as mesmas
    que treinaram o modelo) como se fossem a câmera, soletrando palavras.

    Serve para ver a tela funcionando e para testar tudo sem webcam. As fotos
    do dataset não são espelhadas (o importador também não espelha).
    """

    espelhar = False
    indice = None   # não é uma câmera
    nome = "demonstração (fotos do dataset)"
    PALAVRAS = ("AMOR", "BOM", "LIVRO", "NOME")
    SEGURAR = 1.7      # s por letra (o estabilizador pede 1 s)
    ENTRE_LETRAS = 0.7  # s sem mão entre letras: libera a mesma letra de novo
    ENTRE_PALAVRAS = 2.6  # s sem mão: fecha a palavra (pausa de 2 s)

    def __init__(self, pasta=None, classes=None):
        self.pasta = Path(pasta or config.PASTA_DADOS / "externos" / "mendeley_bsl" / "Preview Images")
        if not self.pasta.exists():
            raise RuntimeError(f"Não achei as fotos de demonstração em {self.pasta}.")
        disponiveis = {p.name for p in self.pasta.iterdir() if p.is_dir()}
        if classes:
            disponiveis &= set(classes)
        self.roteiro = []   # (instante relativo, letra ou None)
        t = 0.5
        for palavra in self.PALAVRAS:
            if not set(palavra) <= disponiveis:
                continue
            for letra in palavra:
                self.roteiro.append((t, letra))
                t += self.SEGURAR
                self.roteiro.append((t, None))
                t += self.ENTRE_LETRAS
            t += self.ENTRE_PALAVRAS - self.ENTRE_LETRAS
        if not self.roteiro:
            raise RuntimeError("Nenhuma palavra de demonstração cabe nas letras do modelo.")
        self.duracao = t
        self._inicio = None      # o relógio do roteiro começa no primeiro frame
        self._cache = {}
        self._rodada = 0

    def _imagem(self, letra):
        chave = (letra, self._rodada % 5)
        if chave not in self._cache:
            arquivos = sorted((self.pasta / letra).glob("*.jpg"))
            foto = cv2.imread(str(arquivos[(self._rodada % 5) * 7 % len(arquivos)]))
            # mesma proporção da câmera (4:3), com a foto quadrada no meio
            lado = foto.shape[0]
            tela = np.full((lado, int(lado * 4 / 3), 3), 22, np.uint8)
            x0 = (tela.shape[1] - lado) // 2
            tela[:, x0:x0 + lado] = foto
            self._cache[chave] = cv2.resize(tela, (640, 480))
        return self._cache[chave]

    def ler(self):
        time.sleep(1 / 25)
        if self._inicio is None:
            self._inicio = time.monotonic()
        t = (time.monotonic() - self._inicio) % self.duracao
        if t < 0.03:
            self._rodada += 1
        letra = None
        for instante, valor in self.roteiro:
            if t >= instante:
                letra = valor
            else:
                break
        if letra is None:
            return np.full((480, 640, 3), 22, np.uint8)
        return self._imagem(letra).copy()

    def fechar(self):
        pass


# ---------------------------------------------------------------------------
# O leitor
# ---------------------------------------------------------------------------
class Leitor:
    """Liga as peças e guarda o estado que a tela precisa mostrar.

    Roda numa thread própria (`iniciar`/`parar`). A tela pergunta o estado com
    `estado()` e pega a última imagem com `ultimo_jpeg()`; os comandos
    (espaço, apagar, ...) são métodos simples. Tudo protegido por um lock.
    """

    def __init__(self, classificador, info, motor=None, movimento=None,
                 tempo=config.TEMPO_ESTAVEL, confianca=config.CONFIANCA_MINIMA):
        self.classificador = preparar_para_tempo_real(classificador)
        self.info = info
        self.motor = motor
        self.movimento = movimento
        self.letras_modelo = [str(c) for c in classificador.classes_]

        self.config = {
            "tempo": float(tempo),
            "confianca": float(confianca),
            "mao": "auto",
            "idioma": motor is not None,
            "pausa_espaco": config.PAUSA_PARA_ESPACO,
        }
        self.estabilizador = EstabilizadorLetras(tempo_estavel=tempo)
        self.texto = MontadorTexto()

        self._lock = threading.RLock()
        self._novo_frame = threading.Condition()
        self._thread = None
        self._parar = threading.Event()
        self._jpeg = None
        self._numero_frame = 0
        self._erro = None
        self._fonte = None
        self._rodando = False

        self._reiniciar_leitura()
        self._n_aceitas = 0
        self._fps = 0.0

    # --- ciclo de vida -------------------------------------------------
    def iniciar(self, criar_fonte, criar_detector, ao_abrir=None):
        """Liga a fonte de imagens e o detector e começa a ler (numa thread).
        `ao_abrir(fonte)` roda quando a fonte abriu com sucesso."""
        with self._lock:
            if self._rodando:
                return
            self._erro = None
            self._parar.clear()
            self._rodando = True
        self._thread = threading.Thread(target=self._executar, args=(criar_fonte, criar_detector, ao_abrir),
                                        daemon=True, name="leitor")
        self._thread.start()

    def parar(self):
        self._parar.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        with self._lock:
            self._rodando = False
            self._jpeg = None
        with self._novo_frame:
            self._novo_frame.notify_all()

    @property
    def rodando(self):
        return self._rodando

    # --- comandos vindos da tela ----------------------------------------
    def espaco(self):
        with self._lock:
            self.texto.espaco()

    def apagar(self):
        with self._lock:
            self.texto.apagar()

    def limpar(self):
        with self._lock:
            self.texto.limpar()

    def alternar_idioma(self):
        with self._lock:
            if self.motor is not None:
                self.config["idioma"] = not self.config["idioma"]
                self.estabilizador.reiniciar()   # a letra da conta antiga não vale na nova

    def aceitar_sugestao(self, numero):
        with self._lock:
            if self.motor is not None and self.config["idioma"] and 0 <= numero < len(self.motor.sugestoes):
                self.texto.substituir_palavra_atual(self.motor.sugestoes[numero])

    def configurar(self, **valores):
        """Ajusta tempo, confiança, mão. Valores fora da faixa são ignorados."""
        with self._lock:
            if "tempo" in valores and 0.3 <= float(valores["tempo"]) <= 3.0:
                self.config["tempo"] = float(valores["tempo"])
                self.estabilizador.tempo_estavel = self.config["tempo"]
            if "confianca" in valores and 0.2 <= float(valores["confianca"]) <= 0.95:
                self.config["confianca"] = float(valores["confianca"])
            if "pausa_espaco" in valores and 0.0 <= float(valores["pausa_espaco"]) <= 6.0:
                self.config["pausa_espaco"] = float(valores["pausa_espaco"])
            if valores.get("mao") in ("auto", "direita", "esquerda"):
                self.config["mao"] = valores["mao"]

    # --- o que a tela lê ------------------------------------------------
    def ultimo_jpeg(self, depois_de=-1, espera=1.0):
        """(número, bytes) do frame mais novo que `depois_de`; espera até `espera` s."""
        with self._novo_frame:
            if self._numero_frame <= depois_de:
                self._novo_frame.wait(timeout=espera)
            return self._numero_frame, self._jpeg

    def estado(self):
        with self._lock:
            motor = self.motor if self.config["idioma"] else None
            troca = None
            if motor is not None and self._letra and self._letra_camera and self._letra != self._letra_camera:
                troca = {"camera": self._letra_camera, "idioma": self._letra}
            return {
                "rodando": self._rodando,
                "fonte": self._fonte.nome if self._fonte else None,
                "camera": self._fonte.indice if self._fonte else None,
                "erro": self._erro,
                "fps": round(self._fps, 1),
                "mao": self._tem_mao,
                "lado": self._lado,
                "letra": self._letra,
                "confianca": round(self._confianca, 3),
                "valida": self._valida is not None,
                "progresso": round(self.estabilizador.progresso, 3),
                "bloqueada": self.estabilizador.bloqueada,
                "texto": self.texto.texto,
                "palavra_atual": self.texto.palavra_atual,
                "sugestoes": list(motor.sugestoes) if motor is not None else [],
                "troca": troca,
                "aceitas": self._n_aceitas,
                "ultima_aceita": self._ultima_aceita,
                "config": dict(self.config),
                "idioma_disponivel": self.motor is not None,
                "letras_modelo": self.letras_modelo,
                "banco": self.info.get("origem_dados"),
                "n_amostras": self.info.get("n_amostras"),
                "acuracia": self.info.get("acuracia_validacao"),
                "validacao": self.info.get("validacao"),
                "movimento": self.movimento is not None,
            }

    # --- por dentro -----------------------------------------------------
    def _reiniciar_leitura(self):
        self._tem_mao = False
        self._lado = None
        self._letra = None
        self._letra_camera = None
        self._confianca = 0.0
        self._valida = None
        self._ultima_aceita = None

    def _executar(self, criar_fonte, criar_detector, ao_abrir=None):
        fonte = detector = None
        try:
            fonte = criar_fonte()
            detector = criar_detector()
            if ao_abrir is not None:
                ao_abrir(fonte)
            with self._lock:
                self._fonte = fonte
                self._reiniciar_leitura()
                self.estabilizador.reiniciar()
            ultima_vez_com_mao = time.monotonic()
            espaco_feito = False
            anterior = time.monotonic()
            while not self._parar.is_set():
                frame = fonte.ler()
                if frame is None:
                    raise RuntimeError("A câmera parou de enviar imagens.")
                if fonte.espelhar:
                    frame = cv2.flip(frame, 1)
                maos = detector.detectar(frame)
                mao = maos[0] if maos else None
                agora = time.monotonic()
                with self._lock:
                    ultima_vez_com_mao, espaco_feito = self._processar(
                        frame, mao, agora, ultima_vez_com_mao, espaco_feito)
                    self._fps = 0.9 * self._fps + 0.1 / max(agora - anterior, 1e-6)
                anterior = agora
                ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
                if ok:
                    with self._novo_frame:
                        self._jpeg = jpeg.tobytes()
                        self._numero_frame += 1
                        self._novo_frame.notify_all()
        except Exception as erro:  # a tela mostra o motivo em vez de travar
            with self._lock:
                self._erro = str(erro) or erro.__class__.__name__
        finally:
            for peca in (detector, fonte):
                try:
                    if peca is not None:
                        peca.fechar()
                except Exception:
                    pass
            with self._lock:
                self._rodando = False
                self._fonte = None
                self._reiniciar_leitura()

    def _processar(self, frame, mao, agora, ultima_vez_com_mao, espaco_feito):
        """Um frame. Chamado com o lock já tomado."""
        cfg = self.config
        motor = self.motor if cfg["idioma"] else None
        letra = letra_camera = valida = None
        confianca = 0.0
        lado = None
        if motor is not None:
            motor.atualizar_contexto(self.texto.texto)   # sugestões também com a mão fora
        if mao is not None:
            lado = mao.lado if cfg["mao"] == "auto" else cfg["mao"]
            letra, confianca, valida, letra_camera = classificar(
                self.classificador, mao, lado, cfg["confianca"], motor, self.texto.texto)
            ultima_vez_com_mao = agora
            espaco_feito = False
            desenho.desenhar_mao(frame, mao.pontos)
        elif (cfg["pausa_espaco"] > 0 and not espaco_feito
              and agora - ultima_vez_com_mao >= cfg["pausa_espaco"]):
            # Mão fora da câmera por um tempo = fim da palavra. Só uma vez por
            # ausência: senão o espaço voltaria depois de um BACKSPACE.
            self.texto.espaco()
            espaco_feito = True

        aceita = self.estabilizador.atualizar(valida, agora)
        if self.movimento is not None:
            com_movimento = self.movimento.atualizar(mao, agora, lado)
            if com_movimento is not None:
                aceita = com_movimento
                self.estabilizador.reiniciar()   # os frames do gesto não viram letra parada
        if aceita is not None:
            self.texto.adicionar_letra(aceita)
            self._n_aceitas += 1
            self._ultima_aceita = aceita

        self._tem_mao = mao is not None
        self._lado = lado
        self._letra, self._letra_camera = letra, letra_camera
        self._confianca, self._valida = confianca, valida
        return ultima_vez_com_mao, espaco_feito


def criar_leitor(caminho_modelo=config.ARQUIVO_CLASSIFICADOR, com_idioma=True,
                 caminho_movimento=config.ARQUIVO_MODELO_MOVIMENTO, **opcoes):
    """Carrega modelo, motor de linguagem e (se existir) o modelo de J/Z."""
    classificador, info = carregar_modelo(caminho_modelo)
    motor = carregar_linguagem(config.ARQUIVO_LINGUAGEM, classificador.classes_) if com_idioma else None
    return Leitor(classificador, info, motor=motor, movimento=carregar_movimento(caminho_movimento), **opcoes)
