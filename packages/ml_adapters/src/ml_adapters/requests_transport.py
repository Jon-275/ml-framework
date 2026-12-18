"""The ``requests`` transport for :class:`ml_http.HTTPClient`, used by the CRM connectors.

The CRM connectors keep a ``requests.Session`` (connection pooling, and the
seam their tests replace). This module is the only place in the packages
that sends with ``requests``; the retry, redirect, deadline and breaker
policy is :mod:`ml_http`'s. Every request is sent with
``allow_redirects=False`` (the client checks redirects) and ``stream=True``,
so the body is read with a bound.
"""

from __future__ import annotations

import time
import weakref
from collections.abc import Callable
from typing import Any, Protocol

import requests
import urllib3.response
from ml_http import Request, SocketTimeout, read_bounded, socket_timeout_setter

__all__ = ["RequestsTransport", "Response", "SessionLike", "new_session"]

#: The response type the CRM code handles.
Response = requests.Response


class SessionLike(Protocol):
    """What the transport and the connectors use of a ``requests.Session``.

    A ``requests.Session`` is one; so is a test double with these methods
    (``connector._session`` is the seam tests replace).
    """

    def post(
        self,
        url: str,
        data: dict[str, str] | None = None,
        *,
        timeout: float,
        allow_redirects: bool,
        stream: bool,
    ) -> requests.Response:
        """Send a form POST (a token grant)."""
        ...

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        json: Any,
        params: dict[str, Any] | None,
        data: dict[str, str] | bytes | None,
        timeout: float,
        allow_redirects: bool,
        stream: bool,
    ) -> requests.Response:
        """Send any other request."""
        ...

    def close(self) -> None:
        """Release pooled connections."""
        ...


def new_session() -> requests.Session:
    """A fresh pooled session."""
    return requests.Session()


class RequestsTransport:
    """Sends one request with the session ``session()`` returns at call time.

    Looking the session up per call keeps ``connector._session`` replaceable.
    """

    transport_errors: tuple[type[BaseException], ...] = (requests.RequestException,)

    def __init__(self, session: Callable[[], SessionLike]) -> None:
        """Wrap a function returning the session to send with."""
        self._session = session

    def send(
        self,
        request: Request,
        *,
        timeout: float,
        max_bytes: int,
        sink: Callable[[bytes], object] | None,
    ) -> requests.Response:
        """Send ``request`` without following redirects; read at most ``max_bytes``."""
        session = self._session()
        budget = request.time_budget
        deadline = time.monotonic() + budget if budget is not None else None
        if request.data is not None and request.method == "POST" and not request.headers:
            # Token grants: a form post with no other headers.
            resp = session.post(
                request.url,
                data=dict(request.data),
                timeout=timeout,
                allow_redirects=False,
                stream=True,
            )
        else:
            resp = session.request(
                request.method,
                request.url,
                headers=dict(request.headers),
                json=request.json,
                params=dict(request.params) if request.params is not None else None,
                data=dict(request.data) if request.data is not None else request.body,
                timeout=timeout,
                allow_redirects=False,
                stream=True,
            )
        _bound(resp, request.method, request.url, max_bytes, sink, deadline, timeout)
        return resp


def _bound(
    resp: requests.Response,
    method: str,
    url: str,
    max_bytes: int,
    sink: Callable[[bytes], object] | None,
    deadline: float | None = None,
    timeout: float | None = None,
) -> None:
    """Read the body into ``resp`` with a bound (already-built responses are checked as is).

    ``deadline`` (``time.monotonic()``) stops a body still arriving when the
    call's time budget is spent (``Request.time_budget``); each blocking read
    waits at most the time left (and never more than ``timeout``).
    """
    status = resp.status_code
    stream = sink if sink is not None and 200 <= status < 300 else None
    if resp.raw is None:  # built in memory (tests): the content is already there
        content = resp.content or b""
        resp._content = read_bounded(
            _reader(content),
            url=url,
            max_bytes=max_bytes,
            declared=None,
            sink=stream,
            deadline=deadline,
        )
        return
    bodiless = method == "HEAD" or status in (204, 304) or status < 200
    # iter_content decodes gzip/deflate, so Content-Length counts the bytes read
    # only for an unencoded body. urllib3 also refuses a short body itself
    # (enforce_content_length), which surfaces as a RequestException.
    encoded = resp.headers.get("Content-Encoding", "identity").strip().lower() != "identity"
    control = _timeout_setter(resp, timeout) if deadline is not None else None
    if control is not None:
        _restore_on_release(resp.raw, control)
    try:
        content = read_bounded(
            _arrived_reader(resp) if deadline is not None else _iter_reader(resp),
            url=url,
            max_bytes=max_bytes,
            declared=None if bodiless else resp.headers.get("Content-Length"),
            sink=stream,
            exact=not encoded,
            deadline=deadline,
            set_timeout=control,
        )
    except BaseException:
        resp.close()
        raise
    finally:
        # Error and close paths; a no-op once the release hook has run.
        if control is not None:
            control.restore()
    resp._content = content


def _timeout_setter(resp: requests.Response, timeout: float | None) -> SocketTimeout | None:
    """A :class:`SocketTimeout` over the socket urllib3 reads ``resp`` from, or None."""
    connection = getattr(resp.raw, "connection", None)
    sock = getattr(connection, "sock", None)
    return socket_timeout_setter(sock, timeout if timeout is not None else float("inf"))


def _restore_on_release(raw: Any, control: SocketTimeout) -> None:
    """Restore the socket's timeout just before urllib3 gives the connection back.

    urllib3 returns the connection to the session's shared pool from inside
    ``read()`` (at Content-Length or the end of the body), before
    :func:`read_bounded` returns. Another thread may check it out at once, so
    the timeout is put back before the connection is released, and
    ``control`` touches the socket no more after that.

    The hook holds ``raw`` weakly and its class's method, not the bound method:
    a strong reference would make a cycle (``raw`` -> hook -> ``raw``), and the
    response, with the file reading its socket, would live until the cyclic
    garbage collector ran, keeping a closed session's connection open.
    """
    release = getattr(type(raw), "release_conn", None)
    if not callable(release):
        return
    owner = weakref.ref(raw)

    def release_conn() -> None:
        """Restore the timeout, stop changing it, then release the connection."""
        control.release()
        target = owner()
        if target is not None:
            release(target)

    # The instance attribute is found before the method, so urllib3's own
    # ``self.release_conn()`` calls (and requests' close) go through it.
    raw.release_conn = release_conn


def _reader(content: bytes) -> Callable[[int], bytes]:
    """A ``read(n)`` over bytes already in memory, for bodies ``requests`` has read."""
    view = memoryview(content)
    offset = [0]

    def read(size: int) -> bytes:
        """Return up to ``size`` bytes, or ``b""`` at the end of the body."""
        chunk = bytes(view[offset[0] : offset[0] + size])
        offset[0] += len(chunk)
        return chunk

    return read


def _arrived_reader(resp: requests.Response) -> Callable[[int], bytes]:
    """A ``read(n)`` that returns the bytes that have arrived (decoded), for deadline checks.

    ``iter_content`` blocks until a whole chunk is in, so a body trickling in
    a byte at a time could not be stopped at the call's deadline. This reads
    with urllib3's ``read1`` and maps its errors to the ``requests``
    exceptions ``iter_content`` raises, so failures look the same to callers.
    A raw stream without ``read1`` falls back to ``iter_content``.
    """
    from urllib3.exceptions import DecodeError, ProtocolError, ReadTimeoutError, SSLError

    raw = resp.raw
    if not isinstance(raw, urllib3.response.BaseHTTPResponse):
        return _iter_reader(resp)

    def read(size: int) -> bytes:
        """Return up to ``size`` bytes that have arrived, or ``b""`` at the end."""
        try:
            return bytes(raw.read1(size, decode_content=True))
        except ProtocolError as exc:
            raise requests.exceptions.ChunkedEncodingError(exc) from exc
        except DecodeError as exc:
            raise requests.exceptions.ContentDecodingError(exc) from exc
        except ReadTimeoutError as exc:
            raise requests.exceptions.ConnectionError(exc) from exc
        except SSLError as exc:
            raise requests.exceptions.SSLError(exc) from exc

    return read


def _iter_reader(resp: requests.Response) -> Callable[[int], bytes]:
    """A ``read(n)`` over ``resp.iter_content`` (which decodes gzip and chunking)."""
    chunks = resp.iter_content(chunk_size=64 * 1024)
    pending = [b""]

    def read(size: int) -> bytes:
        """Return up to ``size`` bytes, or ``b""`` at the end of the body."""
        while len(pending[0]) < size:
            try:
                pending[0] += next(chunks)
            except StopIteration:
                break
        chunk, pending[0] = pending[0][:size], pending[0][size:]
        return chunk

    return read
