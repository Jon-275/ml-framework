"""Typed client errors, each with a stable upper-snake-case ``code``.

The codes match the CRM connectors' (``INSECURE_URL``, ``REDIRECT_REFUSED``,
``RATE_LIMIT_DEFERRED``), so a caller can map one to the other without
reading messages.

The contract for callers that do not import this package:

* **Every error is an** ``OSError``, as ``urllib.error.URLError``,
  ``urllib.error.HTTPError`` and ``requests.RequestException`` are, so code
  that caught ``OSError`` around ``urlopen`` (or ``(OSError, ValueError)``)
  still catches every failed request: a connection failure, a deadline, a
  deferral, an open circuit and an error status.
* **Refusals are also** ``ValueError``: an insecure URL, a refused redirect
  and an oversized body (these were ``ValueError`` before).
* Connection failures are ``ConnectionError``; a passed deadline is
  ``TimeoutError``.

Catch :class:`HTTPClientError` to handle them all on purpose, and read
``code`` to tell them apart.

Messages name the scheme, host and path of a URL, never its query string,
which can carry an API key.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "CircuitOpenError",
    "ConnectionFailedError",
    "DeadlineExceededError",
    "HTTPClientError",
    "HTTPStatusError",
    "InsecureURLError",
    "RateLimitDeferredError",
    "RedirectRefusedError",
    "ResponseTooLargeError",
    "TooManyRedirectsError",
    "safe_url",
]


def safe_url(url: str) -> str:
    """``scheme://host[:port]/path`` of ``url``: no query, fragment or user info."""
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        port = f":{parts.port}" if parts.port else ""
    except ValueError:
        return "<unparseable URL>"
    if not parts.scheme and not host:
        return parts.path or "<empty URL>"
    if ":" in host:
        host = f"[{host}]"
    return f"{parts.scheme}://{host}{port}{parts.path}"


class HTTPClientError(OSError):
    """A request failed in the client. ``code`` is stable; ``message`` is for people."""

    code = "HTTP_CLIENT_ERROR"

    def __init__(
        self,
        message: str,
        *,
        url: str = "",
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        """Create the error; ``url`` is reduced with :func:`safe_url`."""
        super().__init__(message)
        self.message = message
        self.url = safe_url(url) if url else ""
        self.status_code = status_code
        self.retryable = retryable


class InsecureURLError(HTTPClientError, ValueError):
    """The URL is not ``https`` (plain ``http`` is allowed only to a loopback host)."""

    code = "INSECURE_URL"


class RedirectRefusedError(HTTPClientError, ValueError):
    """A redirect was not followed: a credential-bearing call, a downgrade or a disallowed host.

    ``location`` is the redirect target reduced with :func:`safe_url`.
    """

    code = "REDIRECT_REFUSED"

    def __init__(
        self,
        message: str,
        *,
        url: str = "",
        status_code: int | None = None,
        location: str = "",
    ) -> None:
        """Create the error with the redirect's status and target."""
        super().__init__(message, url=url, status_code=status_code)
        self.location = safe_url(location) if location else ""


class TooManyRedirectsError(RedirectRefusedError):
    """The redirect chain was longer than the call allows."""

    code = "TOO_MANY_REDIRECTS"


class ResponseTooLargeError(HTTPClientError, ValueError):
    """The response body was larger than the call's ``max_bytes``."""

    code = "RESPONSE_TOO_LARGE"


class ConnectionFailedError(HTTPClientError, ConnectionError):
    """The request could not be completed (DNS, connect, TLS, read timeout, reset).

    ``original`` is the transport's own exception.
    """

    code = "CONNECTION_FAILED"

    def __init__(self, message: str, *, url: str = "", original: BaseException) -> None:
        """Create the error around the transport's exception."""
        super().__init__(message, url=url, retryable=True)
        self.original = original


class DeadlineExceededError(HTTPClientError, TimeoutError):
    """The call's deadline passed before another request could start."""

    code = "DEADLINE_EXCEEDED"

    def __init__(self, message: str, *, url: str = "") -> None:
        """Create the error; retrying later may succeed."""
        super().__init__(message, url=url, retryable=True)


class RateLimitDeferredError(HTTPClientError):
    """The server asked to wait (``Retry-After``) longer than the call's deadline allows.

    Nothing was retried. ``retry_at`` is when the server said it accepts
    requests again; ``wait`` is the requested wait in seconds; ``response``
    is the transport's response that carried the header.
    """

    code = "RATE_LIMIT_DEFERRED"

    def __init__(
        self,
        message: str,
        *,
        url: str = "",
        status_code: int | None,
        wait: float,
        response: Any = None,
    ) -> None:
        """Create the error with the requested wait."""
        super().__init__(message, url=url, status_code=status_code, retryable=True)
        self.wait = wait
        self.retry_at = datetime.now(UTC) + timedelta(seconds=wait)
        self.response = response


class CircuitOpenError(HTTPClientError):
    """The host's circuit breaker is open: recent calls failed, so this one was not sent.

    ``retry_after`` is the seconds until a trial call is allowed (0 while a
    trial is already in flight); ``retry_at`` is the same as a time.
    """

    code = "CIRCUIT_OPEN"

    def __init__(self, message: str, *, host: str, retry_after: float) -> None:
        """Create the error for ``host``."""
        super().__init__(message, retryable=True)
        self.host = host
        self.retry_after = retry_after
        self.retry_at = datetime.now(UTC) + timedelta(seconds=retry_after)


class HTTPStatusError(HTTPClientError):
    """A response's status was not the one the caller needs (see ``raise_for_status``)."""

    code = "HTTP_STATUS"
