"""Local fake HTTP and HTTPS servers for the client tests.

``fake_servers`` starts two loopback servers sharing one route table: an
https server with a throwaway self-signed certificate (made with the
``openssl`` command) and a plain http server. Every request either receives
is recorded, so a test can prove that nothing reached the http "sink".
"""

from __future__ import annotations

import shutil
import ssl
import subprocess
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

#: A route: (handler, server) -> (status, headers, body). ``body=None`` with
#: no Content-Length streams until the connection closes.
Route = Callable[["_Handler", "FakeServers"], tuple[int, dict[str, str], bytes]]


@dataclass
class FakeServers:
    """Both servers' URLs, the shared route table and what each received."""

    https_url: str = ""
    http_url: str = ""
    ssl_context: ssl.SSLContext | None = None
    routes: dict[str, Route] = field(default_factory=dict)
    https_seen: list[tuple[str, str, dict[str, str]]] = field(default_factory=list)
    http_seen: list[tuple[str, str, dict[str, str]]] = field(default_factory=list)
    counters: dict[str, int] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def hit(self, path: str) -> int:
        """Count one request to ``path`` and return how many came before it."""
        with self.lock:
            seen = self.counters.get(path, 0)
            self.counters[path] = seen + 1
            return seen


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    servers: FakeServers
    secure: bool

    def _any(self) -> None:
        """Answer any request from the route table (404 when none matches)."""
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length:
            self.rfile.read(length)
        path = self.path.split("?", 1)[0]
        seen = self.servers.https_seen if self.secure else self.servers.http_seen
        seen.append((self.command, self.path, dict(self.headers.items())))
        route = self.servers.routes.get(path)
        headers: dict[str, str]
        if route is None:
            status, headers, body = 404, {}, b"no route"
        else:
            status, headers, body = route(self, self.servers)
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        if "Content-Length" not in headers:
            if headers.get("X-Stream") == "1":
                self.send_header("Connection", "close")
                self.close_connection = True
            else:
                self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    do_GET = do_POST = do_PATCH = do_PUT = do_DELETE = do_HEAD = _any

    def log_message(self, *args: Any) -> None:
        """Keep test output quiet."""


def _self_signed(directory: Path) -> tuple[Path, Path]:
    """Write a one-day self-signed certificate for 127.0.0.1 and localhost."""
    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.fail("the TLS fake server needs the openssl command")
    cert, key = directory / "cert.pem", directory / "key.pem"
    subprocess.run(
        [
            openssl,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=localhost",
            "-addext",
            "subjectAltName=IP:127.0.0.1,DNS:localhost",
            "-keyout",
            str(key),
            "-out",
            str(cert),
        ],
        check=True,
        capture_output=True,
    )
    return cert, key


@pytest.fixture(scope="session")
def _certificate(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    return _self_signed(tmp_path_factory.mktemp("tls"))


@pytest.fixture
def fake_servers(_certificate: tuple[Path, Path]) -> Iterator[FakeServers]:
    """An https and an http loopback server sharing one route table."""
    cert, key = _certificate
    servers = FakeServers()

    class Secure(_Handler):
        pass

    class Plain(_Handler):
        pass

    Secure.servers = Plain.servers = servers
    Secure.secure, Plain.secure = True, False
    https = ThreadingHTTPServer(("127.0.0.1", 0), Secure)
    server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_context.load_cert_chain(cert, key)
    https.socket = server_context.wrap_socket(https.socket, server_side=True)
    http = ThreadingHTTPServer(("127.0.0.1", 0), Plain)
    servers.https_url = f"https://127.0.0.1:{https.server_address[1]}"
    servers.http_url = f"http://127.0.0.1:{http.server_address[1]}"
    client_context = ssl.create_default_context(cafile=str(cert))
    servers.ssl_context = client_context
    for server in (https, http):
        server.daemon_threads = True
        server.block_on_close = False
    threads = [
        threading.Thread(target=s.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        for s in (https, http)
    ]
    for thread in threads:
        thread.start()
    try:
        yield servers
    finally:
        for server in (https, http):
            server.shutdown()
            server.server_close()


class FakeClock:
    """A monotonic clock that only moves when the client sleeps (or a test says so)."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def clock() -> FakeClock:
    """A fake clock whose ``sleep`` advances it."""
    return FakeClock()
