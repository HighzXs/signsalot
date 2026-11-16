"""Detector de mãos: uma camada fina em cima do MediaPipe.

Por quê uma camada própria: o resto do projeto só precisa de "me dê os 21
pontos da mão neste frame". Se a API do MediaPipe mudar, só este arquivo muda.

Usamos a API "Tasks" (HandLandmarker), que existe no MediaPipe 0.10 e no 1.0.
A API antiga (mp.solutions.hands) foi removida no MediaPipe 1.0.
"""

import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from . import config

_LADOS = {"Right": "direita", "Left": "esquerda"}


@dataclass
class Mao:
    """Uma mão detectada em um frame."""

    pontos: np.ndarray       # (21, 3): x e y de 0 a 1 na imagem; z relativo ao pulso
    lado: str                # "direita" ou "esquerda"
    confianca_lado: float    # certeza do MediaPipe sobre o lado (0 a 1)
    largura: int             # tamanho do frame, necessário para normalizar depois
    altura: int


def garantir_modelo_mao(caminho=config.ARQUIVO_MODELO_MAO):
    """Garante que o arquivo do modelo de mãos existe (baixa uma única vez)."""
    caminho = Path(caminho)
    if caminho.exists() and caminho.stat().st_size > 0:
        return caminho
    caminho.parent.mkdir(parents=True, exist_ok=True)
    print(f"Baixando o modelo de mãos do MediaPipe (uma vez só) para {caminho} ...")
    temporario = caminho.with_suffix(".baixando")
    try:
        urllib.request.urlretrieve(config.URL_MODELO_MAO, temporario)
        temporario.replace(caminho)
    except Exception as erro:
        temporario.unlink(missing_ok=True)
        raise SystemExit(
            "Não consegui baixar o modelo de mãos.\n"
            f"Baixe manualmente:\n  {config.URL_MODELO_MAO}\n"
            f"e salve como:\n  {caminho}\n(erro: {erro})"
        )
    return caminho


class DetectorMaos:
    """Encontra mãos em frames de vídeo e devolve os 21 pontos de cada uma."""

    def __init__(self, max_maos=1, confianca_minima=0.5, caminho_modelo=None, modo_video=True):
        # modo_video=False é para fotos soltas (importar_imagens.py): cada
        # imagem é analisada do zero, sem "lembrar" da anterior.
        self._modo_video = modo_video
        caminho = garantir_modelo_mao(caminho_modelo or config.ARQUIVO_MODELO_MAO)
        opcoes = vision.HandLandmarkerOptions(
            # Passamos os bytes em vez do caminho: no Windows o MediaPipe pode
            # falhar ao abrir caminhos com acento (ex.: C:\Users\João\...).
            base_options=mp_python.BaseOptions(model_asset_buffer=caminho.read_bytes()),
            # Modo VIDEO: o MediaPipe aproveita o frame anterior para seguir a
            # mão, o que é mais rápido e mais estável do que detectar do zero.
            running_mode=vision.RunningMode.VIDEO if modo_video else vision.RunningMode.IMAGE,
            num_hands=max_maos,
            min_hand_detection_confidence=confianca_minima,
            min_hand_presence_confidence=confianca_minima,
            min_tracking_confidence=confianca_minima,
        )
        self._detector = vision.HandLandmarker.create_from_options(opcoes)
        self._inicio = time.monotonic()
        self._ultimo_ms = -1

    def detectar(self, frame_bgr):
        """Recebe um frame do OpenCV (BGR) e devolve uma lista de Mao.

        Importante: passe o frame JÁ ESPELHADO (cv2.flip(frame, 1)), como num
        espelho. O MediaPipe decide "direita/esquerda" supondo imagem espelhada.
        """
        altura, largura = frame_bgr.shape[:2]
        # O OpenCV entrega BGR; o MediaPipe espera RGB.
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        imagem = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if self._modo_video:
            # O modo VIDEO exige um relógio que só anda para a frente.
            agora_ms = int((time.monotonic() - self._inicio) * 1000)
            if agora_ms <= self._ultimo_ms:
                agora_ms = self._ultimo_ms + 1
            self._ultimo_ms = agora_ms
            resultado = self._detector.detect_for_video(imagem, agora_ms)
        else:
            resultado = self._detector.detect(imagem)

        maos = []
        for pontos, lados in zip(resultado.hand_landmarks, resultado.handedness):
            categoria = lados[0]
            maos.append(Mao(
                pontos=np.array([[p.x, p.y, p.z] for p in pontos], dtype=np.float64),
                lado=_LADOS.get(categoria.category_name, "direita"),
                confianca_lado=float(categoria.score or 0.0),
                largura=largura,
                altura=altura,
            ))
        return maos

    def fechar(self):
        self._detector.close()

    # Permite usar "with DetectorMaos() as detector:" e fechar sozinho no fim.
    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.fechar()
