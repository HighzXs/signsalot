"""Servidor local da tela web (só biblioteca padrão, só no seu computador).

    /               tela inicial (ui/index.html)
    /leitor         a tela do leitor (ui/leitor.html)
    /video          a imagem da câmera, em MJPEG (um <img> mostra direto)
    /api/estado     o estado do leitor em JSON
    /api/acao       comandos (POST): iniciar, parar, espaço, apagar, ...

Por segurança escuta só em 127.0.0.1, confere o cabeçalho Host (contra
"DNS rebinding") e exige um cabeçalho próprio nos comandos, o que impede que
uma página de outro site mande comandos para a sua câmera.
"""

import json
import mimetypes
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import config
from .camera import ler_camera_padrao, listar_cameras, salvar_camera_padrao
from .detector import DetectorMaos
from .leitor import FonteCamera, FonteImagens

PASTA_UI = config.RAIZ / "ui"
CABECALHO_COMANDO = "X-Leitor"
PAGINAS = {"/": "index.html", "/leitor": "leitor.html"}


class Servidor:
    def __init__(self, leitor, camera=None, demo=False, pasta_ui=PASTA_UI, porta=0, listar=listar_cameras):
        self.leitor = leitor
        self.camera = ler_camera_padrao() if camera is None else camera
        self.demo = demo
        self._listar = listar
        self._cameras = []            # última lista encontrada
        self._procurando = False
        self._ja_procurou = False
        self._trava_cameras = threading.Lock()
        self.pasta_ui = Path(pasta_ui).resolve()
        servidor = self
        self._http = ThreadingHTTPServer(("127.0.0.1", porta), lambda *a, **k: _Pedido(servidor, *a, **k))
        self._http.daemon_threads = True
        self.porta = self._http.server_address[1]
        self.url = f"http://127.0.0.1:{self.porta}"
        self._thread = threading.Thread(target=self._http.serve_forever, daemon=True, name="http")

    def iniciar(self):
        self._thread.start()
        return self.url

    def fechar(self):
        self.leitor.parar()
        self._http.shutdown()
        self._http.server_close()

    # --- câmeras --------------------------------------------------------
    def procurar_cameras(self):
        """Procura as câmeras numa thread (cada número vazio demora para falhar)."""
        with self._trava_cameras:
            if self._procurando:
                return
            self._procurando = True

        def trabalho():
            try:
                achadas = self._listar(em_uso=self.leitor.estado().get("camera"))
            except Exception:
                achadas = []
            with self._trava_cameras:
                self._cameras = achadas
                self._procurando = False
                self._ja_procurou = True

        threading.Thread(target=trabalho, daemon=True, name="procurar-cameras").start()

    def estado_cameras(self):
        em_uso = self.leitor.estado().get("camera")
        with self._trava_cameras:
            return {"cameras": list(self._cameras), "procurando": self._procurando,
                    "atual": em_uso, "padrao": self.camera}

    @staticmethod
    def _lembrar_camera(fonte):
        if getattr(fonte, "indice", None) is not None:
            salvar_camera_padrao(fonte.indice)

    def hosts_aceitos(self):
        return {f"127.0.0.1:{self.porta}", f"localhost:{self.porta}"}

    # --- comandos -------------------------------------------------------
    def comando(self, dados):
        acao = dados.get("acao")
        leitor = self.leitor
        if acao == "iniciar":
            demo = bool(dados.get("demo", self.demo))
            camera = int(dados.get("camera", self.camera))
            classes = leitor.letras_modelo
            if demo:
                criar_fonte = lambda: FonteImagens(classes=classes)  # noqa: E731
            else:
                criar_fonte = lambda: FonteCamera(camera)            # noqa: E731
            criar_detector = lambda: DetectorMaos(max_maos=1, modo_video=not demo)  # noqa: E731
            leitor.iniciar(criar_fonte, criar_detector, ao_abrir=self._lembrar_camera)
            self.camera = camera
        elif acao == "camera":
            # troca de câmera = para a leitura e começa de novo com o outro número
            indice = int(dados.get("indice", -1))
            if not 0 <= indice <= 9:
                return False
            leitor.parar()
            return self.comando({"acao": "iniciar", "demo": False, "camera": indice})
        elif acao == "parar":
            leitor.parar()
        elif acao == "espaco":
            leitor.espaco()
        elif acao == "apagar":
            leitor.apagar()
        elif acao == "limpar":
            leitor.limpar()
        elif acao == "idioma":
            leitor.alternar_idioma()
        elif acao == "sugestao":
            leitor.aceitar_sugestao(int(dados.get("numero", -1)))
        elif acao == "config":
            leitor.configurar(**{k: v for k, v in dados.items() if k != "acao"})
        else:
            return False
        return True


class _Pedido(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def __init__(self, servidor, *args, **kwargs):
        self.servidor = servidor
        super().__init__(*args, **kwargs)

    def log_message(self, *_):   # sem barulho no console
        pass

    def _host_ok(self):
        if self.headers.get("Host") in self.servidor.hosts_aceitos():
            return True
        self.send_error(403, "Host não permitido")
        return False

    def _enviar(self, codigo, corpo, tipo, cache=False):
        self.send_response(codigo)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(corpo)))
        if not cache:
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(corpo)

    def do_GET(self):
        if not self._host_ok():
            return
        caminho = self.path.split("?", 1)[0]
        if caminho == "/api/estado":
            corpo = json.dumps(self.servidor.leitor.estado(), ensure_ascii=False).encode("utf-8")
            return self._enviar(200, corpo, "application/json; charset=utf-8")
        if caminho == "/api/cameras":
            if "atualizar=1" in self.path or not self.servidor._ja_procurou:
                self.servidor.procurar_cameras()
            corpo = json.dumps(self.servidor.estado_cameras(), ensure_ascii=False).encode("utf-8")
            return self._enviar(200, corpo, "application/json; charset=utf-8")
        if caminho == "/video":
            return self._video()
        arquivo = PAGINAS.get(caminho, caminho.lstrip("/"))
        alvo = (self.servidor.pasta_ui / arquivo).resolve()
        if self.servidor.pasta_ui not in alvo.parents or not alvo.is_file():
            return self.send_error(404)
        tipo = mimetypes.guess_type(alvo.name)[0] or "application/octet-stream"
        if tipo.startswith("text/") or tipo in ("application/javascript", "application/json"):
            tipo += "; charset=utf-8"
        self._enviar(200, alvo.read_bytes(), tipo)

    def do_POST(self):
        if not self._host_ok():
            return
        if self.path != "/api/acao" or self.headers.get(CABECALHO_COMANDO) != "1":
            return self.send_error(403)
        try:
            tamanho = int(self.headers.get("Content-Length", "0"))
            dados = json.loads(self.rfile.read(min(tamanho, 10_000)) or b"{}")
            ok = self.servidor.comando(dados)
        except (ValueError, TypeError, json.JSONDecodeError):
            return self.send_error(400)
        self._enviar(200 if ok else 400, json.dumps({"ok": ok}).encode("utf-8"), "application/json")

    def _video(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        leitor = self.servidor.leitor
        numero = -1
        try:
            while True:
                numero, jpeg = leitor.ultimo_jpeg(numero)
                if not leitor.rodando:
                    break
                if jpeg is None:
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
