"""The one outbound HTTP client: retry policy, deadline, redirects, breaker, refresh.

Extracted from the CRM connectors' ``_send``. One call (:meth:`HTTPClient.send`):

1. refuses a URL that is not https (plain http only to a loopback host);
2. asks the host's circuit breaker for admission (fails fast when open),
   and asks again for every other host a redirect leads to, before anything
   is sent there; each host's outcome is settled once, from the call's final
   answer from that host (a 429 or 401 that is retried settles nothing);
3. sends; a connection failure or a 5xx is retried only for an idempotent
   request (a create that timed out may have been committed), a status in
   ``always_retry_statuses`` (429) always;
4. waits with exponential backoff and full jitter, ``U(0, min(cap, base *
   2**(n-1)))``, and never past the call's deadline: a wait that would pass
   it ends the retries;
5. honours ``Retry-After``; a wait longer than the time left raises
   :class:`~ml_http.errors.RateLimitDeferredError` at once, without
   sleeping (the CRM connectors' ``RATE_LIMIT_DEFERRED``);
6. on a 401 with ``auth``, refreshes the token once per call, single-flight
   across threads, and replays;
7. checks every redirect hop: a credential-bearing call never follows one;
   other calls follow https -> https only (http only between loopback
   hosts), up to ``max_redirects`` hops and, with ``allowed_hosts``, only to
   those hosts; a hop to another host drops ``Authorization`` and cookies;
8. reads at most ``max_bytes`` of the body.
"""

from __future__ import annotations

import email.utils
import random as _random
import threading
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

from .breaker import CircuitBreaker, CircuitBreakerRegistry
from .errors import (
    ConnectionFailedError,
    DeadlineExceededError,
    HTTPClientError,
    RateLimitDeferredError,
    RedirectRefusedError,
    TooManyRedirectsError,
    safe_url,
)
from .refresh import SingleFlightRefresh
from .transport import Request, ResponseLike, Transport
from .urls import check_redirect, host_of, require_secure_url

__all__ = [
    "DEFAULT_MAX_BYTES",
    "DEFAULT_MAX_REDIRECTS",
    "IDEMPOTENT_METHODS",
    "REDIRECT_STATUSES",
    "HTTPClient",
    "RetryPolicy",
    "backoff_delay",
    "parse_retry_after",
]

#: Methods retried after a connection failure or 5xx unless the caller says otherwise.
IDEMPOTENT_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "PUT", "DELETE"})
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
#: Default bound on a response body.
DEFAULT_MAX_BYTES = 32 * 1024 * 1024
#: Default bound on redirect hops for calls that may follow them.
DEFAULT_MAX_REDIRECTS = 5
#: Headers never carried to another host by a redirect hop.
_CREDENTIAL_HEADERS = frozenset({"authorization", "proxy-authorization", "cookie"})
_JITTER = _random.SystemRandom()

Headers = Mapping[str, str] | Callable[[], Mapping[str, str]] | None


@dataclass(frozen=True)
class RetryPolicy:
    """How one call retries.

    Attributes:
        max_retries: Retries after the first attempt.
        deadline: Seconds one call may run, waits included.
        backoff_base: Ceiling of the first backoff wait, doubled per retry.
        backoff_cap: Largest backoff ceiling.
        retry_after_statuses: Statuses whose ``Retry-After`` is honoured.
        always_retry_statuses: Statuses retried even for a non-idempotent
            request, because the server did not process it (429).
        default_retry_after: Wait for a ``retry_after_statuses`` answer with
            no usable header; None uses the backoff instead.
        max_retry_after: Longest ``Retry-After`` read (longer is clamped)
            before it is compared with the deadline.
        deadline_bounds_requests: When True (the default), each request's
            timeout is cut to the time left and no request starts after the
            deadline. When False the deadline bounds only the waits between
            attempts (the CRM connectors' ``retry_deadline``).
    """

    max_retries: int = 3
    deadline: float = 60.0
    backoff_base: float = 0.5
    backoff_cap: float = 30.0
    retry_after_statuses: frozenset[int] = field(default_factory=lambda: frozenset({429, 503}))
    always_retry_statuses: frozenset[int] = field(default_factory=lambda: frozenset({429}))
    default_retry_after: float | None = None
    max_retry_after: float = 7 * 24 * 3600.0
    deadline_bounds_requests: bool = True

    def __post_init__(self) -> None:
        """Reject values that cannot be a policy."""
        if self.max_retries < 0:
            raise ValueError("max_retries must be 0 or more")
        if self.deadline < 0:
            raise ValueError("deadline must be 0 or more seconds")
        if not 0 < self.backoff_base <= self.backoff_cap:
            raise ValueError("backoff_base must be positive and no larger than backoff_cap")


def parse_retry_after(
    value: str | None, *, max_wait: float, now: datetime | None = None
) -> float | None:
    """The wait a ``Retry-After`` header asks for, clamped to ``[0, max_wait]``.

    Accepts delta-seconds (``"120"``) and HTTP dates (a past date is 0).
    Returns None when the header is missing or unreadable.
    """
    if not value or not value.strip():
        return None
    text = value.strip()
    try:
        wait = float(text)
    except ValueError:
        try:
            when = email.utils.parsedate_to_datetime(text)
        except (TypeError, ValueError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        wait = (when - (now or datetime.now(UTC))).total_seconds()
    if wait != wait:  # NaN
        return None
    return max(0.0, min(wait, max_wait))


def backoff_delay(attempt: int, *, base: float, cap: float, random: Callable[[], float]) -> float:
    """Full-jitter exponential backoff before retry ``attempt`` (1-based)."""
    return random() * min(cap, base * 2.0 ** (attempt - 1))


def _default_sleep(seconds: float) -> None:
    """Sleep (looked up at call time, so tests that patch ``time.sleep`` still work)."""
    time.sleep(seconds)


def _default_clock() -> float:
    """The monotonic clock used for deadlines and backoff."""
    return time.monotonic()


#: Breakers this thread holds an admission for (breaker id -> nesting depth).
_HELD = threading.local()


def _held() -> dict[int, int]:
    """This thread's held breaker admissions (breaker id -> depth), created on first use."""
    held: dict[int, int] | None = getattr(_HELD, "breakers", None)
    if held is None:
        held = _HELD.breakers = {}
    return held


class _Admission:
    """One call's admission to one host's breaker, settled exactly once.

    The outcome is settled from the call's final result for that host, never
    from an intermediate answer (a 429 or a 401 that is retried). A call made
    on the same thread while an outer call holds the same host's breaker (a
    token refresh inside a call) is nested: it is admitted without taking a
    slot and settles nothing, so it can neither be refused by its own outer
    call's half-open trial nor counted twice. The outer call's result counts.
    """

    def __init__(self, breaker: CircuitBreaker) -> None:
        """Admit the call to ``breaker``, or join an outer admission on this thread as nested."""
        held = _held()
        self.breaker = breaker
        self.nested = id(breaker) in held
        self.trial = False if self.nested else breaker.acquire()
        self.settled = self.nested
        if not self.nested:
            held[id(breaker)] = 1

    def _settle(self, record: Callable[[bool], None]) -> None:
        """Record the outcome with ``record`` once; later calls and nested admissions do nothing."""
        if self.settled:
            return
        self.settled = True
        _held().pop(id(self.breaker), None)
        record(self.trial)

    def success(self) -> None:
        """Settle as a success: the host answered."""
        self._settle(self.breaker.record_success)

    def failure(self) -> None:
        """Settle as a failure: count it against the host's breaker."""
        self._settle(self.breaker.record_failure)

    def release(self) -> None:
        """Settle without evidence either way (the call never reached the host)."""
        self._settle(self.breaker.release)

    def settle(self, response: ResponseLike) -> None:
        """Settle from a final response: a 5xx is a failure, anything else a success."""
        if response.status_code >= 500:
            self.failure()
        else:
            self.success()


def _scrub(text: str, url: str) -> str:
    """``text`` without ``url``'s query string (an exception message may quote it)."""
    try:
        query = urlsplit(url).query
    except ValueError:
        return text
    return text.replace(query, "<query>") if query else text


class HTTPClient[R: ResponseLike]:
    """Sends requests through ``transport`` with one retry, redirect and breaker policy.

    ``clock`` (monotonic seconds), ``sleep`` and ``random`` (uniform in
    ``[0, 1)``) are injectable so tests never sleep for real. Breakers are
    per host and live in ``breakers``; pass one registry to several clients
    to share them.
    """

    def __init__(
        self,
        transport: Transport[R],
        *,
        retry: RetryPolicy | None = None,
        timeout: float = 30.0,
        max_bytes: int = DEFAULT_MAX_BYTES,
        max_redirects: int = DEFAULT_MAX_REDIRECTS,
        breakers: CircuitBreakerRegistry | None = None,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
        random: Callable[[], float] | None = None,
    ) -> None:
        """Create the client; see the class docstring for the injectable parts."""
        if not timeout > 0:
            raise ValueError("timeout must be a positive number of seconds")
        if max_bytes < 1 or max_redirects < 0:
            raise ValueError("max_bytes must be positive and max_redirects 0 or more")
        self.transport = transport
        self.retry = retry or RetryPolicy()
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.max_redirects = max_redirects
        self._clock = clock or _default_clock
        self._sleep = sleep or _default_sleep
        self._random = random or _JITTER.random
        self.breakers = breakers or CircuitBreakerRegistry(clock=self._clock)

    def backoff(self, attempt: int, deadline: float, policy: RetryPolicy | None = None) -> bool:
        """Sleep before retry ``attempt`` (1-based); False, without sleeping, past ``deadline``."""
        policy = policy or self.retry
        delay = backoff_delay(
            attempt, base=policy.backoff_base, cap=policy.backoff_cap, random=self._random
        )
        if self._clock() + delay > deadline:
            return False
        self._sleep(delay)
        return True

    def get(self, url: str, **kwargs: Any) -> R:
        """``send("GET", url, ...)``."""
        return self.send("GET", url, **kwargs)

    def send(
        self,
        method: str,
        url: str,
        *,
        headers: Headers = None,
        json: Any = None,
        data: Mapping[str, str] | None = None,
        body: bytes | None = None,
        params: Mapping[str, Any] | None = None,
        idempotent: bool | None = None,
        credentials: bool = False,
        follow_redirects: bool | None = None,
        allowed_hosts: Collection[str] | None = None,
        max_redirects: int | None = None,
        max_bytes: int | None = None,
        sink: Callable[[bytes], object] | None = None,
        retry: RetryPolicy | None = None,
        timeout: float | None = None,
        before_attempt: Callable[[], None] | None = None,
        on_response: Callable[[R], None] | None = None,
        auth: SingleFlightRefresh | None = None,
    ) -> R:
        """Send one call and return its final response (any status).

        Args:
            headers: Headers, or a function returning them (called before
                every attempt, so a refreshed token is picked up).
            idempotent: Whether a connection failure or 5xx may be retried;
                defaults to True for GET, HEAD, OPTIONS, PUT and DELETE.
            credentials: The call carries a secret (token, client secret):
                redirects are never followed.
            follow_redirects: Follow checked https -> https redirects
                (default: unless ``credentials``).
            allowed_hosts: Hosts a redirect may lead to.
            sink: Receives a 2xx body in chunks instead of ``content``.
            before_attempt: Called before every attempt (a rate limiter).
            on_response: Called with every response (quota headers).
            auth: Refreshes the token once per call on a 401.

        Raises:
            InsecureURLError: ``url`` is not https (or http to loopback).
            CircuitOpenError: the host's breaker is open.
            ConnectionFailedError: the request could not be completed.
            DeadlineExceededError: the deadline passed before a request.
            RateLimitDeferredError: ``Retry-After`` is past the deadline.
            RedirectRefusedError: a redirect was not followed.
            TooManyRedirectsError: more than ``max_redirects`` hops.
            ResponseTooLargeError: the body is over ``max_bytes``.
        """
        method = method.upper()
        require_secure_url(url)
        policy = retry or self.retry
        if idempotent is None:
            idempotent = method in IDEMPOTENT_METHODS
        follow = (not credentials) if follow_redirects is None else follow_redirects
        follow = follow and not credentials
        # held[0] is the admission for the host the call is talking to now; a
        # redirect to another host settles it and admits the target host.
        held = [_Admission(self.breakers.get(host_of(url)))]
        try:
            response = self._run(
                Request(method, url, {}, json, data, body, params),
                headers=headers,
                idempotent=idempotent,
                follow=follow,
                allowed_hosts=allowed_hosts,
                max_redirects=self.max_redirects if max_redirects is None else max_redirects,
                max_bytes=max_bytes or self.max_bytes,
                sink=sink,
                policy=policy,
                timeout=timeout or self.timeout,
                before_attempt=before_attempt,
                on_response=on_response,
                auth=auth,
                held=held,
            )
        except ConnectionFailedError:
            held[0].failure()
            raise
        except RateLimitDeferredError as exc:
            # A deferred 429 means the host is up and asked us to wait; a deferred
            # 5xx (503 with a long Retry-After) means it is failing.
            if exc.status_code is not None and exc.status_code >= 500:
                held[0].failure()
            else:
                held[0].success()
            raise
        except BaseException:
            held[0].release()
            raise
        held[0].settle(response)
        return response

    def _run(
        self,
        first: Request,
        *,
        headers: Headers,
        idempotent: bool,
        follow: bool,
        allowed_hosts: Collection[str] | None,
        max_redirects: int,
        max_bytes: int,
        sink: Callable[[bytes], object] | None,
        policy: RetryPolicy,
        timeout: float,
        before_attempt: Callable[[], None] | None,
        on_response: Callable[[R], None] | None,
        auth: SingleFlightRefresh | None,
        held: list[_Admission],
    ) -> R:
        """Send ``first`` with retries, checked redirects and refresh until a final result or error.

        Each host reached is admitted to its own breaker and appended to ``held``;
        the caller settles the last one from the final response.
        """
        origin = host_of(first.url)
        current = first
        deadline = self._clock() + policy.deadline
        attempt = hops = 0
        refreshed = False
        streamed = [0]

        def counting_sink(chunk: bytes) -> None:
            """Count streamed bytes (so a partial body is never retried) and pass them on."""
            streamed[0] += len(chunk)
            if sink is not None:
                sink(chunk)

        while True:
            if before_attempt is not None:
                before_attempt()
            request_timeout = timeout
            time_budget: float | None = None
            if policy.deadline_bounds_requests:
                remaining = deadline - self._clock()
                if remaining <= 0:
                    raise DeadlineExceededError(
                        f"{current.method} {safe_url(current.url)}: the {policy.deadline:.0f}s "
                        "deadline passed before the request was made",
                        url=current.url,
                    )
                request_timeout = min(timeout, remaining)
                time_budget = remaining  # the body read stops at the deadline too
            seen = auth.generation if auth is not None else 0
            sent_headers = dict(headers() if callable(headers) else headers or {})
            if host_of(current.url) != origin:
                sent_headers = {
                    k: v for k, v in sent_headers.items() if k.lower() not in _CREDENTIAL_HEADERS
                }
            request = Request(
                current.method,
                current.url,
                sent_headers,
                current.json,
                current.data,
                current.body,
                current.params,
                time_budget=time_budget,
            )
            try:
                response = self.transport.send(
                    request,
                    timeout=request_timeout,
                    max_bytes=max_bytes,
                    sink=counting_sink if sink is not None else None,
                )
            except ConnectionFailedError:
                # A transport's own failure (a body shorter than its Content-Length)
                # gets the same retry rule as a connection error, but never once
                # bytes have reached the caller's sink.
                if (
                    idempotent
                    and not streamed[0]
                    and attempt < policy.max_retries
                    and self.backoff(attempt + 1, deadline, policy)
                ):
                    attempt += 1
                    continue
                raise
            except HTTPClientError:
                raise
            except self.transport.transport_errors as exc:
                if (
                    idempotent
                    and not streamed[0]
                    and attempt < policy.max_retries
                    and self.backoff(attempt + 1, deadline, policy)
                ):
                    attempt += 1
                    continue
                detail = _scrub(f"{type(exc).__name__}: {exc}", current.url)
                raise ConnectionFailedError(
                    f"{current.method} {safe_url(current.url)} failed: {detail}",
                    url=current.url,
                    original=exc,
                ) from exc
            if on_response is not None:
                on_response(response)
            status = response.status_code
            if status in REDIRECT_STATUSES:
                location = response.headers.get("Location", "") or ""
                if not follow:
                    raise RedirectRefusedError(
                        f"{current.method} {safe_url(current.url)} was redirected (HTTP {status}) "
                        f"to {safe_url(location) if location else 'another URL'}; redirects are "
                        "not followed for requests that carry credentials or tokens",
                        url=current.url,
                        status_code=status,
                        location=location,
                    )
                hops += 1
                if hops > max_redirects:
                    raise TooManyRedirectsError(
                        f"{first.method} {safe_url(first.url)}: more than {max_redirects} "
                        "redirect(s)",
                        url=first.url,
                        status_code=status,
                        location=location,
                    )
                target = check_redirect(
                    current.url, location, status_code=status, allowed_hosts=allowed_hosts
                )
                if host_of(target) != host_of(current.url):
                    # This host answered (with a redirect); the target host has its
                    # own breaker, checked before anything is sent to it.
                    held[0].success()
                    held[0] = _Admission(self.breakers.get(host_of(target)))
                if status == 303 or (status in (301, 302) and current.method == "POST"):
                    current = Request("GET", target)
                else:
                    current = Request(
                        current.method, target, {}, current.json, current.data, current.body
                    )
                continue
            if status == 401 and auth is not None and not refreshed:
                refreshed = True
                if auth.refresh(seen):
                    continue
                return response
            if status in policy.retry_after_statuses and (
                idempotent or status in policy.always_retry_statuses
            ):
                wait = parse_retry_after(
                    response.headers.get("Retry-After"), max_wait=policy.max_retry_after
                )
                if wait is None:
                    wait = policy.default_retry_after
                if wait is not None:
                    if self._clock() + wait > deadline:
                        raise RateLimitDeferredError(
                            f"{current.method} {safe_url(current.url)}: HTTP {status} with "
                            f"Retry-After {wait:.0f}s, past the {policy.deadline:.0f}s deadline; "
                            "deferred, not retried",
                            url=current.url,
                            status_code=status,
                            wait=wait,
                            response=response,
                        )
                    if attempt < policy.max_retries:
                        attempt += 1
                        self._sleep(wait)
                        continue
                    return response
            if (
                (status in policy.always_retry_statuses or (500 <= status < 600 and idempotent))
                and attempt < policy.max_retries
                and self.backoff(attempt + 1, deadline, policy)
            ):
                attempt += 1
                continue
            return response
