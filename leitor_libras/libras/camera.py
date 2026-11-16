"""Abre a webcam e confere se este OpenCV consegue mostrar janelas."""

import sys

import cv2

from . import config

_SEM_JANELA = """
Este OpenCV foi instalado SEM suporte a janelas (cv2.imshow não funciona).
Causa comum: o pacote "opencv-python-headless" instalado junto com outro OpenCV.

Solução recomendada: usar um ambiente virtual só para este projeto
(passo a passo no README.md, seção "Instalação").

Solução rápida no Python atual:
  pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python
  pip install opencv-contrib-python
"""


def exigir_janela_opencv():
    """Para logo no início, com uma mensagem clara, se não der para abrir janela.

    Por quê: sem esta checagem o erro só aparece depois de abrir a câmera, com
    uma mensagem em inglês que não explica como resolver.
    """
    for linha in cv2.getBuildInformation().splitlines():
        if linha.strip().startswith("GUI:"):
            if "NONE" in linha.upper():
                raise SystemExit(_SEM_JANELA)
            return


def abrir_camera(indice=0, largura=config.LARGURA_CAMERA, altura=config.ALTURA_CAMERA):
    """Abre a webcam e devolve o objeto de captura do OpenCV."""
    # No Windows o backend DirectShow costuma abrir bem mais rápido.
    if sys.platform == "win32":
        camera = cv2.VideoCapture(indice, cv2.CAP_DSHOW)
        if not camera.isOpened():
            camera.release()
            camera = cv2.VideoCapture(indice)
    else:
        camera = cv2.VideoCapture(indice)
    if not camera.isOpened():
        camera.release()
        raise SystemExit(
            f"Não consegui abrir a câmera {indice}. Feche outros programas que "
            "usam a câmera ou tente outro número com --camera 1."
        )
    # 640x480 é suficiente para o MediaPipe e mantém o vídeo fluido.
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, largura)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, altura)
    # Fila curta = menos atraso entre o gesto e a imagem (nem toda câmera aceita).
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return camera


def janela_fechada(nome):
    """True se o usuário fechou a janela no X."""
    try:
        return cv2.getWindowProperty(nome, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


# --- Qual câmera usar -------------------------------------------------------
ARQUIVO_CAMERA_PADRAO = config.PASTA_DADOS / "camera_padrao.txt"


def ler_camera_padrao(padrao=0):
    """Câmera escolhida da última vez (ou `padrao` se não houver)."""
    try:
        return max(0, int(ARQUIVO_CAMERA_PADRAO.read_text(encoding="utf-8").strip()))
    except (OSError, ValueError):
        return padrao


def salvar_camera_padrao(indice):
    try:
        ARQUIVO_CAMERA_PADRAO.parent.mkdir(parents=True, exist_ok=True)
        ARQUIVO_CAMERA_PADRAO.write_text(str(int(indice)), encoding="utf-8")
    except OSError:
        pass  # só deixamos de lembrar a escolha; não vale derrubar o programa


def nomes_das_cameras():
    """Nomes pelo DirectShow, na mesma ordem dos números do OpenCV.

    Precisa do pacote opcional `pygrabber` (pip install pygrabber). Sem ele
    devolve [] e a lista mostra só "Câmera 0", "Câmera 1"...
    """
    try:
        import comtypes
        from pygrabber.dshow_graph import FilterGraph
    except ImportError:
        return []
    try:
        comtypes.CoInitialize()   # cada thread precisa inicializar o COM
        try:
            return list(FilterGraph().get_input_devices())
        finally:
            comtypes.CoUninitialize()
    except Exception:
        return []


def _abre(indice):
    """Abre do mesmo jeito que abrir_camera (DirectShow, depois o padrão) e fecha."""
    tentativas = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
    for backend in tentativas:
        camera = cv2.VideoCapture(indice, backend)
        abriu = camera.isOpened()
        camera.release()
        if abriu:
            return True
    return False


def listar_cameras(em_uso=None, maximo=6):
    """[{"indice": 0, "nome": "..."}, ...] das câmeras que abrem.

    A câmera em uso já está aberta e não abriria de novo: entra na lista sem
    teste. Procurar leva alguns segundos (cada número vazio demora para falhar),
    por isso o servidor faz isso numa thread.
    """
    nomes = nomes_das_cameras()
    if nomes:
        return [{"indice": i, "nome": nome} for i, nome in enumerate(nomes)]
    achadas = []
    for i in range(maximo):
        if i != em_uso and not _abre(i):
            continue
        achadas.append({"indice": i, "nome": f"Câmera {i}"})
    return achadas
