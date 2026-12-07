r"""
Acesso de fora de casa sem conta e sem mexer no roteador: tunel rapido do Cloudflare (trycloudflare.com).

- O endereco do tunel muda toda vez que ele liga. Para o celular achar o endereco novo, o PC publica o endereco
  CIFRADO no ntfy.sh (canal de canal.txt); so quem tem a chave (chave.txt) consegue ler.
- O celular ganha a chave e o canal uma vez, em casa (POST /parear com a senha de 6 numeros).
- A cifra usa so a biblioteca padrao (o app em Kotlin faz exatamente a mesma conta):
      k         = sha256(chave em utf-8)
      claro     = json {"url": url, "t": segundos}
      nonce     = 16 bytes aleatorios
      fluxo     = hmac_sha256(k, "enc" + nonce + i em 4 bytes big-endian), i = 0, 1, 2... cortado no tamanho do claro
      cifrado   = claro XOR fluxo
      etiqueta  = hmac_sha256(k, "mac" + nonce + cifrado)[:16]
      mensagem  = base64 padrao (com "=") de nonce + cifrado + etiqueta

Baixar so o cloudflared (o instalador chama):  python remoto.py --baixar
"""
import atexit
import base64
import hashlib
import hmac
import json
import os
import re
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

AQUI = Path(__file__).resolve().parent
CLOUDFLARED = AQUI / "bin" / "cloudflared.exe"
URL_CLOUDFLARED = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
NTFY = "https://ntfy.sh"
REPUBLICAR_S = 6 * 3600          # o ntfy.sh guarda as mensagens por 12 h: publica de novo antes disso
ESPERAS = [5, 30, 120, 600]      # religar o tunel quando ele cai: 5 s, 30 s, 2 min, depois a cada 10 min
_URL_TUNEL = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


# ---------- segredos ----------

def segredo(arquivo: Path, gerar) -> str:
    """Le o segredo do arquivo; se faltar, cria. Nunca imprime o conteudo."""
    valor = arquivo.read_text(encoding="utf-8").strip() if arquivo.exists() else ""
    if not valor:
        valor = gerar()
        arquivo.write_text(valor, encoding="utf-8")
    return valor


# ---------- cifra ----------

def _fluxo(k: bytes, nonce: bytes, n: int) -> bytes:
    partes, i = [], 0
    while sum(map(len, partes)) < n:
        partes.append(hmac.new(k, b"enc" + nonce + i.to_bytes(4, "big"), hashlib.sha256).digest())
        i += 1
    return b"".join(partes)[:n]


def cifrar(chave: str, url: str, t: int | None = None) -> str:
    k = hashlib.sha256(chave.encode("utf-8")).digest()
    claro = json.dumps({"url": url, "t": int(time.time()) if t is None else t}).encode()
    nonce = os.urandom(16)
    ct = bytes(a ^ b for a, b in zip(claro, _fluxo(k, nonce, len(claro))))
    tag = hmac.new(k, b"mac" + nonce + ct, hashlib.sha256).digest()[:16]
    return base64.b64encode(nonce + ct + tag).decode()


def decifrar(chave: str, mensagem: str) -> dict:
    """Confere a etiqueta e devolve {"url", "t"}. Chave errada ou mensagem mexida -> ValueError."""
    k = hashlib.sha256(chave.encode("utf-8")).digest()
    bruto = base64.b64decode(mensagem.strip(), validate=True)
    if len(bruto) < 33:
        raise ValueError("mensagem curta demais")
    nonce, ct, tag = bruto[:16], bruto[16:-16], bruto[-16:]
    if not hmac.compare_digest(tag, hmac.new(k, b"mac" + nonce + ct, hashlib.sha256).digest()[:16]):
        raise ValueError("etiqueta nao confere (chave errada ou mensagem alterada)")
    return json.loads(bytes(a ^ b for a, b in zip(ct, _fluxo(k, nonce, len(ct)))))


# ---------- cloudflared ----------

def baixar_cloudflared() -> Path:
    """Garante bin/cloudflared.exe (uns 60 MB, baixado so uma vez)."""
    if CLOUDFLARED.exists() and CLOUDFLARED.stat().st_size > 1_000_000:
        return CLOUDFLARED
    from baixar_modelos import baixar  # mesmo download com progresso e arquivo .baixando
    print("  baixando o cloudflared (acesso de fora de casa, so na primeira vez)", flush=True)
    baixar(URL_CLOUDFLARED, CLOUDFLARED)
    with open(CLOUDFLARED, "rb") as f:
        if f.read(2) != b"MZ":
            CLOUDFLARED.unlink()
            raise RuntimeError("o arquivo baixado nao e um programa do Windows")
    return CLOUDFLARED


class _Job:
    """Job do Windows com "matar ao fechar": quando este processo morre (janela fechada, Ctrl+C, travou e foi
    finalizado), o Windows mata o cloudflared junto. Sem isso ele ficaria rodando sozinho."""
    def __init__(self):
        self.h = None
        if os.name != "nt":
            return
        try:
            import ctypes
            from ctypes import wintypes

            class Basica(ctypes.Structure):
                _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                            ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                            ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                            ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                            ("SchedulingClass", wintypes.DWORD)]

            class Estendida(ctypes.Structure):
                _fields_ = [("Basica", Basica), ("Io", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                            ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                            ("PeakJobMemoryUsed", ctypes.c_size_t)]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateJobObjectW.restype = wintypes.HANDLE
            k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
            k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
            k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            h = k32.CreateJobObjectW(None, None)
            info = Estendida()
            info.Basica.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if h and k32.SetInformationJobObject(h, 9, ctypes.byref(info), ctypes.sizeof(info)):  # 9 = estendida
                self.h, self._k32 = h, k32
        except Exception:
            self.h = None

    def colocar(self, proc: subprocess.Popen) -> bool:
        if not self.h:
            return False
        return bool(self._k32.AssignProcessToJobObject(self.h, int(proc._handle)))


def _porta_aberta(porta: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", porta), timeout=1):
            return True
    except OSError:
        return False


class Tunel:
    """Liga o cloudflared numa thread, religa quando cai e publica o endereco cifrado no ntfy.sh."""

    def __init__(self, porta: int, chave: str, canal: str, ntfy: str = NTFY, avisar=print):
        self.porta, self._chave, self._canal, self._ntfy = porta, chave, canal, ntfy
        self._avisar = avisar
        self.url: str | None = None
        self.publicado: str | None = None  # ultimo endereco publicado com sucesso
        self.proc: subprocess.Popen | None = None
        self._job = _Job()
        self._parando = False
        self._publicar = threading.Event()
        atexit.register(self.parar)

    @property
    def ativo(self) -> bool:
        return bool(self.url and self.proc and self.proc.poll() is None)

    def iniciar(self) -> "Tunel":
        threading.Thread(target=self._rodar, name="tunel", daemon=True).start()
        threading.Thread(target=self._publicador, name="publicar", daemon=True).start()
        return self

    def parar(self) -> None:
        self._parando = True
        p = self.proc
        if p and p.poll() is None:
            try:
                p.kill()
                p.wait(5)
            except Exception:
                pass

    def _rodar(self) -> None:
        while not _porta_aberta(self.porta) and not self._parando:  # so depois do servidor aceitar conexoes
            time.sleep(0.5)
        falhas = 0
        while not self._parando:
            inicio = time.time()
            try:
                exe = baixar_cloudflared()
                self._uma_vez(exe)
            except Exception as e:
                self._avisar(f"  (acesso de fora de casa: {e})")
            self.url = None
            if self._parando:
                return
            falhas = 0 if time.time() - inicio > 15 * 60 else falhas + 1  # ficou bastante no ar: recomeca a conta
            espera = ESPERAS[min(max(falhas, 1), len(ESPERAS)) - 1]
            self._avisar(f"  Acesso de fora de casa: caiu, tentando de novo em {espera} s")
            time.sleep(espera)

    def _uma_vez(self, exe: Path) -> None:
        flags = 0
        if os.name == "nt":  # sem Ctrl+C da janela (quem desliga e o job/atexit) e sem janela propria
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        self.proc = subprocess.Popen(
            [str(exe), "tunnel", "--url", f"http://127.0.0.1:{self.porta}", "--no-autoupdate"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            creationflags=flags, cwd=str(exe.parent))
        self._job.colocar(self.proc)
        if self._parando:
            self.proc.kill()
        # le a saida ate o fim (se parar de ler, o cloudflared trava com o cano cheio)
        for bruto in self.proc.stderr:
            if self.url is None:
                m = _URL_TUNEL.search(bruto.decode("utf-8", "replace"))
                if m and "api.trycloudflare.com" not in m.group(0):
                    self.url = m.group(0)
                    self._avisar(f"  Acesso de fora de casa: ativo (pareie o celular uma vez em casa)  {self.url}")
                    self._publicar.set()
        self.proc.wait()

    def _publicador(self) -> None:
        proxima = None  # quando publicar de novo o mesmo endereco
        erros = 0
        while not self._parando:
            espera = None if proxima is None else max(1.0, proxima - time.time())
            self._publicar.wait(espera)
            self._publicar.clear()
            url = self.url
            if not url or self._parando:
                proxima = None
                continue
            try:
                self.publicar_agora(url)
                erros = 0
                proxima = time.time() + REPUBLICAR_S
            except Exception as e:
                erros += 1
                proxima = time.time() + min(60 * erros, 15 * 60)  # tenta de novo daqui a pouco
                if erros <= 3:
                    self._avisar(f"  (nao consegui avisar o celular do endereco novo: {e}; tento de novo)")

    def publicar_agora(self, url: str) -> None:
        enviar(f"{self._ntfy}/{self._canal}", cifrar(self._chave, url).encode())
        self.publicado = url


def _contexto_tls() -> ssl.SSLContext:
    """Certificados do Windows + os do certifi (quando instalado). So os do Windows falham em alguns PCs:
    o Windows guarda uma copia vencida do "ISRG Root X2" (Let's Encrypt, usado pelo ntfy.sh) e o Python
    escolhe ela ("certificate has expired")."""
    ctx = ssl.create_default_context()
    try:
        import certifi
        ctx.load_verify_locations(cafile=certifi.where())
    except Exception:
        pass
    return ctx


def enviar(url: str, corpo: bytes, timeout: float = 20) -> None:
    """POST de texto simples. Se o Python nao conseguir conferir o certificado, usa o curl do Windows."""
    req = urllib.request.Request(url, data=corpo, method="POST",
                                 headers={"User-Agent": "nox-ocr", "Content-Type": "text/plain"})
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_contexto_tls()) as r:
            r.read()
        return
    except urllib.error.URLError as e:
        if not isinstance(getattr(e, "reason", None), ssl.SSLError):
            raise
    r = subprocess.run(["curl.exe", "-fsS", "-m", str(int(timeout)), "-A", "nox-ocr", "-H", "Content-Type: text/plain",
                        "--data-binary", "@-", url], input=corpo, capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode != 0:
        raise RuntimeError(f"curl: {r.stderr.decode('utf-8', 'replace').strip()[:200]}")


if __name__ == "__main__":
    if "--baixar" in sys.argv:
        try:
            baixar_cloudflared()
            print("  ok      bin/cloudflared.exe")
        except Exception as e:
            print(f"  AVISO: nao consegui baixar o cloudflared ({e}); o servidor tenta de novo quando ligar")
