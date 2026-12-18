"""Requests, responses and the transports that send them.

A transport sends exactly one request and returns exactly one response: it
never follows a redirect and never retries (the client does both, checking
every hop). It reads at most ``max_bytes`` of the body.

:class:`UrllibTransport` is the standard-library transport, so light modules
(public-data downloads, the gov-data CLI wrappers) need no third-party HTTP
package. Its opener has only the http, https and proxy handlers: no
``file:``, ``ftp:`` or ``data:`` handler and no redirect handler.
"""

from __future__ import annotations

import json as jsonlib
import ssl
import time
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from email.message import Message
from http.client import HTTPException, IncompleteRead
from typing import Any, Protocol, TypeVar
from urllib.parse import urlencode, urlsplit, urlunsplit

from .errors import (
    ConnectionFailedError,
    DeadlineExceededError,
    HTTPStatusError,
    ResponseTooLargeError,
    safe_url,
)

__all__ = [
    "CHUNK_BYTES",
    "Request",
    "Response",
    "ResponseLike",
    "Transport",
    "UrllibTransport",
    "read_bounded",
    "SocketTimeout",
    "socket_timeout_setter",
]

#: Bytes read per chunk when a body is streamed.
CHUNK_BYTES = 64 * 1024


@dataclass(frozen=True)
class Request:
    """One request as a transport sends it.

    Give at most one of ``json`` (sent as JSON), ``data`` (a form) and
    ``body`` (raw bytes). ``params`` are added to the query string.
    ``time_budget`` is the seconds the whole exchange may take, reading the
    body included (the call's remaining deadline); None leaves only the
    per-read socket timeout.
    """

    method: str
    url: str
    headers: Mapping[str, str] = field(default_factory=dict)
    json: Any = None
    data: Mapping[str, str] | None = None
    body: bytes | None = None
    params: Mapping[str, Any] | None = None
    time_budget: float | None = None


class ResponseLike(Protocol):
    """What the client needs from a transport's response."""

    @property
    def status_code(self) -> int:
        """The HTTP status."""
        ...

    @property
    def headers(self) -> Mapping[str, str]:
        """Response headers (case-insensitive lookup)."""
        ...


R_co = TypeVar("R_co", bound=ResponseLike, covariant=True)


class Transport(Protocol[R_co]):
    """Sends one request; never follows redirects or retries."""

    @property
    def transport_errors(self) -> tuple[type[BaseException], ...]:
        """Exceptions that mean the request could not be completed."""
        ...

    def send(
        self,
        request: Request,
        *,
        timeout: float,
        max_bytes: int,
        sink: Callable[[bytes], object] | None,
    ) -> R_co:
        """Send ``request`` and read at most ``max_bytes`` of the body.

        With ``sink``, a 2xx body is streamed into it instead of being kept.

        Raises:
            ResponseTooLargeError: the body is larger than ``max_bytes``.
        """
        ...


@dataclass(frozen=True)
class Response:
    """A response from :class:`UrllibTransport`; ``content`` is empty when streamed."""

    status_code: int
    headers: Mapping[str, str]
    content: bytes
    url: str

    @property
    def ok(self) -> bool:
        """True for a 2xx status."""
        return 200 <= self.status_code < 300

    def json(self) -> Any:
        """The body parsed as JSON."""
        return jsonlib.loads(self.content)

    def raise_for_status(self) -> None:
        """Raise unless the status is 2xx.

        Raises:
            HTTPStatusError: the status is not 2xx.
        """
        if not self.ok:
            raise HTTPStatusError(
                f"HTTP {self.status_code} from {safe_url(self.url)}",
                url=self.url,
                status_code=self.status_code,
                retryable=self.status_code == 429 or self.status_code >= 500,
            )


#: Seconds of tolerance when deciding that a failed read was the deadline's
#: shortened socket timeout firing (timers are not exact to the microsecond).
_DEADLINE_SLACK = 0.05


def _deadline_passed(url: str, total: int) -> DeadlineExceededError:
    """The error for a body from ``url`` still arriving (``total`` bytes in) at the deadline."""
    return DeadlineExceededError(
        f"response from {safe_url(url)}: the call's deadline passed after {total} "
        "bytes of the body; the transfer was stopped",
        url=url,
    )


class SocketTimeout:
    """Shortens a socket's timeout read by read, then puts the original back.

    Call it with the seconds left before each read (it is the ``set_timeout``
    of :func:`read_bounded`); call :meth:`restore` once the body is read, so a
    connection that goes back to a pool keeps its own timeout. Call
    :meth:`release` just before the connection goes back to a pool: it
    restores the timeout and then ignores every later call, because the
    socket may already belong to another request.
    """

    def __init__(self, sock: Any, cap: float) -> None:
        """Wrap ``sock`` (it has ``settimeout``/``gettimeout``); never wait past ``cap``."""
        self._sock = sock
        self._cap = cap
        self._original: float | None = sock.gettimeout()
        self._changed = False
        self._released = False

    def __call__(self, seconds: float) -> None:
        """Let the next blocking read wait at most ``seconds`` (and never past ``cap``)."""
        if self._released:
            return  # back in the pool: no longer this request's socket
        try:
            self._sock.settimeout(max(min(seconds, self._cap), 0.001))
            self._changed = True
        except OSError:
            pass  # already closed (the body ended): no read will block on it

    def restore(self) -> None:
        """Put the socket's original timeout back (a closed or released one is left alone)."""
        if self._released or not self._changed:
            return
        try:
            self._sock.settimeout(self._original)
        except OSError:
            pass  # closed: nothing will use it again
        self._changed = False

    def release(self) -> None:
        """Restore the timeout, then stop touching the socket (it goes back to a pool)."""
        self.restore()
        self._released = True


def socket_timeout_setter(sock: Any, cap: float) -> SocketTimeout | None:
    """A :class:`SocketTimeout` for ``sock``, never above ``cap`` seconds, or None.

    None when ``sock`` has no ``settimeout`` (the connection is not reachable):
    :func:`read_bounded` then still checks the deadline after every read.
    """
    if not callable(getattr(sock, "settimeout", None)) or not callable(
        getattr(sock, "gettimeout", None)
    ):
        return None
    try:
        return SocketTimeout(sock, cap)
    except OSError:
        return None  # already closed


def _too_large(url: str, max_bytes: int) -> ResponseTooLargeError:
    """The error for a response from ``url`` that exceeds ``max_bytes``."""
    return ResponseTooLargeError(
        f"response from {safe_url(url)} is larger than {max_bytes} bytes", url=url
    )


def read_bounded(
    read: Callable[[int], bytes],
    *,
    url: str,
    max_bytes: int,
    declared: str | None,
    sink: Callable[[bytes], object] | None = None,
    exact: bool = True,
    deadline: float | None = None,
    set_timeout: Callable[[float], None] | None = None,
) -> bytes:
    """Read a body in chunks, refusing more than ``max_bytes`` or fewer than promised.

    ``deadline`` (a ``time.monotonic()`` value) stops a body that is still
    arriving when the call's time is up: a server that sends a byte now and
    then never trips the socket timeout, but it cannot outlast the deadline.
    The deadline is checked before and after every read, so a body that ends
    after it is not a success. ``set_timeout`` (see
    :func:`socket_timeout_setter`) is given the seconds left before each
    read, so one blocking read cannot wait past the deadline either; a read
    that fails once the deadline has passed is reported as the deadline.

    ``declared`` is the Content-Length header, checked before anything is
    read. With ``exact`` (the body is not content-decoded, so the header
    counts the bytes read), a body that ends before ``declared`` bytes is a
    truncated transfer. With ``sink`` the chunks go to it and nothing is kept.

    A body with no Content-Length (chunked, or ended by closing the
    connection) cannot be checked for truncation here: a connection closed
    early looks like the end. A checksum (the pinned catalog files, the
    registered archives) is the guard for those.

    Raises:
        ResponseTooLargeError: the declared or actual size is over the bound.
        ConnectionFailedError: fewer bytes arrived than Content-Length promised.
        DeadlineExceededError: the deadline passed before the body ended.
    """
    expected = int(declared) if declared is not None and declared.strip().isdigit() else None
    if expected is not None and expected > max_bytes:
        raise _too_large(url, max_bytes)
    chunks: list[bytes] = []
    total = 0
    while True:
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _deadline_passed(url, total)
            if set_timeout is not None:
                set_timeout(remaining)
        try:
            chunk = read(min(CHUNK_BYTES, max_bytes + 1 - total))
        except Exception as exc:
            # The shortened timeout fired: the deadline, not a connection failure.
            if deadline is not None and time.monotonic() + _DEADLINE_SLACK >= deadline:
                raise _deadline_passed(url, total) from exc
            raise
        if deadline is not None and time.monotonic() > deadline:
            raise _deadline_passed(url, total)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise _too_large(url, max_bytes)
        if sink is None:
            chunks.append(chunk)
        else:
            sink(chunk)
    if exact and expected is not None and total < expected:
        raise ConnectionFailedError(
            f"response from {safe_url(url)} ended after {total} of the {expected} bytes its "
            "Content-Length promised; the transfer was cut short",
            url=url,
            original=IncompleteRead(b"", expected - total),
        )
    return b"".join(chunks)


def _with_params(url: str, params: Mapping[str, Any] | None) -> str:
    """``url`` with ``params`` appended to any query string it already has."""
    if not params:
        return url
    parts = urlsplit(url)
    query = "&".join(q for q in (parts.query, urlencode(params, doseq=True)) if q)
    return urlunsplit(parts._replace(query=query))


class UrllibTransport:
    """The standard-library transport (``urllib.request`` without redirects or ``file:``)."""

    transport_errors: tuple[type[BaseException], ...] = (OSError, HTTPException)

    def __init__(
        self,
        *,
        ssl_context: ssl.SSLContext | None = None,
        proxies: Mapping[str, str] | None = None,
    ) -> None:
        """Build the opener.

        Args:
            ssl_context: TLS settings (a private CA, for example); the
                default verifies certificates against the system store.
            proxies: ``{"https": "http://proxy:3128"}``; ``None`` reads the
                usual ``*_proxy`` environment variables.
        """
        opener = urllib.request.OpenerDirector()
        for handler in (
            urllib.request.ProxyHandler(dict(proxies) if proxies is not None else None),
            urllib.request.HTTPHandler(),
            urllib.request.HTTPSHandler(context=ssl_context or ssl.create_default_context()),
        ):
            opener.add_handler(handler)
        self._opener = opener

    def send(
        self,
        request: Request,
        *,
        timeout: float,
        max_bytes: int,
        sink: Callable[[bytes], object] | None,
    ) -> Response:
        """Send one request; any status (3xx included) comes back as a response."""
        headers = dict(request.headers)
        body = request.body
        if request.json is not None:
            body = jsonlib.dumps(request.json).encode("utf-8")
            headers.setdefault("Content-Type", "application/json")
        elif request.data is not None:
            body = urlencode(request.data).encode("ascii")
            headers.setdefault("Content-Type", "application/x-www-form-urlencoded")
        url = _with_params(request.url, request.params)
        prepared = urllib.request.Request(url, data=body, headers=headers, method=request.method)
        budget = request.time_budget
        deadline = time.monotonic() + budget if budget is not None else None
        with self._opener.open(prepared, timeout=timeout) as raw:
            status = int(raw.status)
            message = Message()
            for name, value in raw.headers.items():
                message[name] = value
            stream = sink if sink is not None and 200 <= status < 300 else None
            # A HEAD answer, a 204 and a 304 carry a Content-Length but no body.
            bodiless = request.method == "HEAD" or status in (204, 304) or status < 200
            control = (
                socket_timeout_setter(_urllib_socket(raw), timeout)
                if deadline is not None
                else None
            )
            try:
                content = read_bounded(
                    # With a deadline, read what has arrived (read1) so a trickling body
                    # is checked between bytes, not after a whole 64 KiB chunk.
                    raw.read1 if deadline is not None else raw.read,
                    url=url,
                    max_bytes=max_bytes,
                    declared=None if bodiless else raw.headers.get("Content-Length"),
                    sink=stream,
                    deadline=deadline,
                    set_timeout=control,
                )
            finally:
                # urllib does not reuse the connection, but put the timeout back anyway.
                if control is not None:
                    control.restore()
        return Response(status, _HeaderView(message), content, url)


def _urllib_socket(raw: Any) -> Any:
    """The socket under a urllib response, or None.

    ``http.client.HTTPResponse`` reads from ``sock.makefile()``, a buffered
    ``SocketIO`` that keeps the socket as ``_sock``; the standard library has
    no public accessor. A response of another shape gives None.
    """
    return getattr(getattr(getattr(raw, "fp", None), "raw", None), "_sock", None)


class _HeaderView(Mapping[str, str]):
    """A read-only, case-insensitive view of response headers."""

    def __init__(self, message: Message) -> None:
        """Wrap the response's ``email.message.Message`` headers."""
        self._message = message

    def __getitem__(self, key: str) -> str:
        """The header's value, matched case-insensitively; ``KeyError`` if absent."""
        value = self._message.get(key)
        if value is None:
            raise KeyError(key)
        return str(value)

    def __iter__(self) -> Iterator[str]:
        """Iterate over the header names."""
        return iter(self._message.keys())

    def __len__(self) -> int:
        """The number of headers."""
        return len(self._message)

    def __repr__(self) -> str:
        """The headers as a plain dict, for debugging."""
        return f"Headers({dict(self._message.items())!r})"
