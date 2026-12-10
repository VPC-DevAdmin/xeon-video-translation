"""Swaps which voice model holds the shared GPU on a two-GPU system.

One card holds the translation LLM and has room for a second MOSS voice replica or
the maya2 voice, not both. This service stops one container and starts the other
through the Docker socket and answers when the started one is ready. It can start
and stop only the two containers named in its environment.

GET  /voice          -> {"loaded": "moss" | "maya" | "both" | "none"}
POST /voice {"want": "moss" | "maya"} -> {"loaded", "changed", "seconds"}
"""
import http.client
import json
import os
import socket
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CONTAINERS = {"moss": os.environ["SWAP_MOSS_CONTAINER"], "maya": os.environ["SWAP_MAYA_CONTAINER"]}
READY = {"moss": os.environ["SWAP_MOSS_READY_URL"], "maya": os.environ["SWAP_MAYA_READY_URL"]}
READY_TIMEOUT = float(os.environ.get("SWAP_READY_TIMEOUT_SECONDS", "240"))
SOCKET = os.environ.get("DOCKER_SOCKET", "/var/run/docker.sock")
_lock = threading.Lock()


class _Docker(http.client.HTTPConnection):
    def __init__(self):
        super().__init__("localhost", timeout=60)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(SOCKET)


def _docker(method, path):
    conn = _Docker()
    try:
        conn.request(method, path)
        response = conn.getresponse()
        body = response.read()
        # 304: already started or already stopped.
        if response.status >= 400:
            raise RuntimeError(f"docker {method} {path}: {response.status} {body[:300].decode(errors='replace')}")
        return json.loads(body) if body else None
    finally:
        conn.close()


def running(voice):
    return bool(_docker("GET", f"/containers/{CONTAINERS[voice]}/json")["State"]["Running"])


def ready(voice):
    try:
        with urllib.request.urlopen(READY[voice], timeout=3) as response:
            return response.status == 200
    except OSError:
        return False


def loaded():
    on = [voice for voice in ("moss", "maya") if running(voice)]
    return "both" if len(on) == 2 else on[0] if on else "none"


def swap(want):
    other = "maya" if want == "moss" else "moss"
    started = time.monotonic()
    with _lock:
        changed = False
        # The other voice leaves first: the card cannot hold both.
        if running(other):
            _docker("POST", f"/containers/{CONTAINERS[other]}/stop?t=10")
            changed = True
        if not running(want):
            _docker("POST", f"/containers/{CONTAINERS[want]}/start")
            changed = True
        deadline = time.monotonic() + READY_TIMEOUT
        while not ready(want):
            if time.monotonic() > deadline:
                raise RuntimeError(f"the {want} voice did not become ready in {READY_TIMEOUT:.0f} s")
            if not running(want):
                raise RuntimeError(f"the {want} voice container stopped while starting")
            time.sleep(0.5)
    return {"loaded": want, "changed": changed, "seconds": round(time.monotonic() - started, 1)}


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        try:
            if self.path == "/ready":
                loaded()
                return self._send(200, {"status": "ok"})
            if self.path == "/voice":
                return self._send(200, {"loaded": loaded()})
            self._send(404, {"error": "not found"})
        except Exception as exc:
            self._send(503, {"error": str(exc)})

    def do_POST(self):
        if self.path != "/voice":
            return self._send(404, {"error": "not found"})
        try:
            want = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}").get("want")
            if want not in CONTAINERS:
                return self._send(422, {"error": "want must be moss or maya"})
            self._send(200, swap(want))
        except Exception as exc:
            self._send(503, {"error": str(exc)})

    def log_message(self, fmt, *args):
        print(self.address_string(), fmt % args, flush=True)


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8000), Handler).serve_forever()
