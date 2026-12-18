"""Which URLs the client may send to, and which redirect hops it may follow."""

from __future__ import annotations

import ipaddress
from collections.abc import Collection
from urllib.parse import urljoin, urlsplit

from .errors import InsecureURLError, RedirectRefusedError, safe_url

__all__ = ["check_redirect", "host_of", "is_loopback", "is_secure_url", "require_secure_url"]


def is_loopback(host: str) -> bool:
    """True for ``localhost``, ``*.localhost`` and loopback IP addresses."""
    host = host.lower().rstrip(".")
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _scheme_host(url: str) -> tuple[str, str]:
    """``url``'s lower-cased scheme and host, or empty strings if it cannot be parsed."""
    try:
        parts = urlsplit(url)
        return parts.scheme.lower(), (parts.hostname or "").lower()
    except ValueError:
        return "", ""


def host_of(url: str) -> str:
    """The lower-case host of ``url`` (empty when it has none)."""
    return _scheme_host(url)[1]


def is_secure_url(url: str) -> bool:
    """True for an ``https`` URL with a host, or plain ``http`` to a loopback host."""
    scheme, host = _scheme_host(url)
    return bool(host) and (scheme == "https" or (scheme == "http" and is_loopback(host)))


def require_secure_url(url: str) -> str:
    """Return ``url`` if the client may send to it, else raise.

    Raises:
        InsecureURLError: ``url`` is not https (or http to a loopback host).
    """
    if is_secure_url(url):
        return url
    scheme, host = _scheme_host(url)
    raise InsecureURLError(
        f"{safe_url(url)} must be an https URL (got scheme {scheme or 'none'!r}, host "
        f"{host or 'none'!r}); plain http is allowed only to a loopback host",
        url=url,
    )


def check_redirect(
    current: str,
    location: str,
    *,
    status_code: int,
    allowed_hosts: Collection[str] | None = None,
) -> str:
    """Resolve the redirect ``location`` against ``current`` and check the hop.

    A hop may never leave ``https``: https -> http is refused even to a
    loopback host. Plain http -> http is allowed only between loopback hosts
    (local fakes). With ``allowed_hosts``, the target's host must be one of
    them.

    Raises:
        RedirectRefusedError: the hop is a downgrade, insecure, or to a host
            outside ``allowed_hosts``.
    """
    if not location:
        raise RedirectRefusedError(
            f"HTTP {status_code} redirect from {safe_url(current)} has no Location",
            url=current,
            status_code=status_code,
        )
    target = urljoin(current, location)
    from_scheme, _ = _scheme_host(current)
    to_scheme, to_host = _scheme_host(target)
    if from_scheme == "https" and to_scheme != "https":
        raise RedirectRefusedError(
            f"redirect from {safe_url(current)} to {safe_url(target)} refused: it leaves https",
            url=current,
            status_code=status_code,
            location=target,
        )
    if not is_secure_url(target):
        raise RedirectRefusedError(
            f"redirect from {safe_url(current)} to {safe_url(target)} refused: only https "
            "(or http between loopback hosts) is followed",
            url=current,
            status_code=status_code,
            location=target,
        )
    if allowed_hosts is not None and to_host not in {h.lower() for h in allowed_hosts}:
        raise RedirectRefusedError(
            f"redirect from {safe_url(current)} to {safe_url(target)} refused: host "
            f"{to_host!r} is not allowed for this download",
            url=current,
            status_code=status_code,
            location=target,
        )
    return target
