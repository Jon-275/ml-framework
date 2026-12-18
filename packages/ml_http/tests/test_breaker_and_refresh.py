"""Circuit breaker per host and single-flight token refresh.

The breaker opens after N failed calls, rejects fast while open, lets one
trial call through after the cooldown (half-open) and closes when it
succeeds. Concurrent 401s refresh the token once.
"""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Any

import pytest
from ml_http import (
    CircuitBreaker,
    CircuitBreakerRegistry,
    CircuitOpenError,
    CircuitState,
    HTTPClient,
    Request,
    Response,
    RetryPolicy,
    SingleFlightRefresh,
    host_of,
)

if TYPE_CHECKING:
    from packages.ml_http.tests.conftest import FakeClock


def _state(breaker: CircuitBreaker) -> CircuitState:
    """The breaker's state now.

    Read through a call so each check sees the current state: a type checker
    narrows ``_state(breaker)`` after one assertion and cannot see that the
    breaker's own calls change it.
    """
    return breaker.state


class Scripted:
    """A transport that answers from ``statuses`` (then ``default``) and counts calls."""

    transport_errors: tuple[type[BaseException], ...] = (OSError,)

    def __init__(self, statuses: list[int] | None = None, default: int = 200) -> None:
        self.statuses = list(statuses or [])
        self.default = default
        self.calls: list[Request] = []
        self.lock = threading.Lock()

    def send(self, request: Request, *, timeout: float, max_bytes: int, sink: Any) -> Response:
        with self.lock:
            self.calls.append(request)
            status = self.statuses.pop(0) if self.statuses else self.default
        if status == 0:
            raise OSError("connection reset")
        return Response(status, {}, b"", request.url)


def _client(transport: Scripted, clock: FakeClock, breakers: CircuitBreakerRegistry) -> Any:
    return HTTPClient(
        transport,
        retry=RetryPolicy(max_retries=0, deadline=5.0),
        breakers=breakers,
        clock=clock,
        sleep=clock.sleep,
    )


# ---------------------------------------------------------------------------
# Circuit breaker
# ---------------------------------------------------------------------------


def test_breaker_opens_after_n_failures_and_rejects_fast(clock: FakeClock) -> None:
    transport = Scripted(default=503)
    breakers = CircuitBreakerRegistry(failure_threshold=3, reset_timeout=30.0, clock=clock)
    client = _client(transport, clock, breakers)
    for _ in range(3):
        assert client.get("https://crm.example.com/x").status_code == 503
    assert breakers.get("crm.example.com").state is CircuitState.OPEN
    with pytest.raises(CircuitOpenError) as err:
        client.get("https://crm.example.com/x")
    assert err.value.code == "CIRCUIT_OPEN"
    assert err.value.retryable is True
    assert err.value.host == "crm.example.com"
    assert err.value.retry_after == pytest.approx(30.0)
    assert len(transport.calls) == 3  # the rejected call never reached the network
    # Another host has its own breaker.
    assert client.get("https://other.example.com/x").status_code == 503


def test_connection_failures_count_and_4xx_do_not(clock: FakeClock) -> None:
    breakers = CircuitBreakerRegistry(failure_threshold=2, reset_timeout=30.0, clock=clock)
    client = _client(Scripted([0, 404, 0, 0]), clock, breakers)
    for _ in range(2):
        try:
            client.get("https://crm.example.com/x")
        except OSError:
            pass
    assert breakers.get("crm.example.com").state is CircuitState.CLOSED  # 404 reset the count
    for _ in range(2):
        with pytest.raises(OSError):
            client.get("https://crm.example.com/x")
    assert breakers.get("crm.example.com").state is CircuitState.OPEN


def test_breaker_goes_half_open_after_the_cooldown_and_closes_on_success(
    clock: FakeClock,
) -> None:
    """Breaker goes half open after the cooldown and closes on success."""
    transport = Scripted([503, 503], default=200)
    breakers = CircuitBreakerRegistry(failure_threshold=2, reset_timeout=10.0, clock=clock)
    client = _client(transport, clock, breakers)
    client.get("https://crm.example.com/x")
    client.get("https://crm.example.com/x")
    breaker = breakers.get("crm.example.com")
    assert _state(breaker) is CircuitState.OPEN
    clock.now += 9.0
    with pytest.raises(CircuitOpenError):
        client.get("https://crm.example.com/x")
    clock.now += 1.0
    assert _state(breaker) is CircuitState.HALF_OPEN
    assert client.get("https://crm.example.com/x").status_code == 200  # the trial call
    assert _state(breaker) is CircuitState.CLOSED


def test_a_failed_trial_reopens_the_breaker(clock: FakeClock) -> None:
    """A failed trial reopens the breaker."""
    breaker = CircuitBreaker("crm.example.com", failure_threshold=1, reset_timeout=5.0, clock=clock)
    breaker.record_failure(breaker.acquire())
    assert _state(breaker) is CircuitState.OPEN
    clock.now += 5.0
    trial = breaker.acquire()
    assert trial is True and _state(breaker) is CircuitState.HALF_OPEN
    with pytest.raises(CircuitOpenError):
        breaker.acquire()  # one trial at a time
    breaker.record_failure(trial)
    assert _state(breaker) is CircuitState.OPEN
    with pytest.raises(CircuitOpenError) as err:
        breaker.acquire()
    assert err.value.retry_after == pytest.approx(5.0)  # a fresh cooldown


def test_a_neutral_trial_frees_the_slot(clock: FakeClock) -> None:
    """A neutral trial frees the slot."""
    breaker = CircuitBreaker("h", failure_threshold=1, reset_timeout=1.0, clock=clock)
    breaker.record_failure(breaker.acquire())
    clock.now += 1.0
    breaker.release(breaker.acquire())
    assert _state(breaker) is CircuitState.HALF_OPEN
    breaker.record_success(breaker.acquire())
    assert _state(breaker) is CircuitState.CLOSED


@pytest.mark.parametrize(
    "kwargs",
    [{"failure_threshold": 0}, {"reset_timeout": 0.0}, {"half_open_max_calls": 0}],
)
def test_breaker_thresholds_are_validated(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        CircuitBreaker("h", **kwargs)


def test_breaker_is_thread_safe() -> None:
    """Breaker is thread safe."""
    breaker = CircuitBreaker("h", failure_threshold=1000, reset_timeout=60.0)
    barrier = threading.Barrier(16)

    def hammer() -> None:
        barrier.wait()
        for _ in range(100):
            try:
                breaker.record_failure(breaker.acquire())
            except CircuitOpenError:
                pass

    threads = [threading.Thread(target=hammer) for _ in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    # 1,600 failures were recorded; the 1,000th opened it and later acquires were rejected.
    assert _state(breaker) is CircuitState.OPEN
    assert breaker.failures == 1000


def test_trial_slots_are_not_oversubscribed_under_concurrency(clock: FakeClock) -> None:
    breaker = CircuitBreaker("h", failure_threshold=1, reset_timeout=1.0, clock=clock)
    breaker.record_failure(breaker.acquire())
    clock.now += 1.0
    admitted: list[bool] = []
    barrier = threading.Barrier(8)

    def try_once() -> None:
        barrier.wait()
        try:
            admitted.append(breaker.acquire())
        except CircuitOpenError:
            pass

    threads = [threading.Thread(target=try_once) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert admitted == [True]


# ---------------------------------------------------------------------------
# Single-flight token refresh
# ---------------------------------------------------------------------------


class TokenServer:
    """Answers 401 unless the request carries the current token (the caller's has expired)."""

    transport_errors: tuple[type[BaseException], ...] = (OSError,)

    def __init__(self, threads: int) -> None:
        self.token = "rotated"
        self.barrier = threading.Barrier(threads)
        self.first_round = threading.local()
        self.calls = 0
        self.lock = threading.Lock()

    def send(self, request: Request, *, timeout: float, max_bytes: int, sink: Any) -> Response:
        with self.lock:
            self.calls += 1
        if not getattr(self.first_round, "done", False):
            self.first_round.done = True
            self.barrier.wait()  # every thread has sent with the old token
        ok = request.headers.get("Authorization") == f"Bearer {self.token}"
        return Response(200 if ok else 401, {}, b"", request.url)


def test_concurrent_401s_refresh_the_token_once(clock: FakeClock) -> None:
    threads = 8
    server = TokenServer(threads)
    state = {"token": "old"}
    refreshes: list[float] = []

    def refresh() -> bool:
        refreshes.append(time.monotonic())
        time.sleep(0.05)  # long enough for every other 401 to arrive meanwhile
        state["token"] = server.token
        return True

    auth = SingleFlightRefresh(refresh)
    client = HTTPClient(server, retry=RetryPolicy(max_retries=0), clock=clock, sleep=clock.sleep)
    results: list[int] = []

    def call() -> None:
        response = client.get(
            "https://crm.example.com/x",
            headers=lambda: {"Authorization": f"Bearer {state['token']}"},
            auth=auth,
        )
        results.append(response.status_code)

    workers = [threading.Thread(target=call) for _ in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert len(refreshes) == 1
    assert results == [200] * threads
    assert server.calls == 2 * threads  # each call replayed once with the new token


def test_a_failed_refresh_returns_the_401_and_a_later_401_tries_again(clock: FakeClock) -> None:
    outcomes = [False, True]
    auth = SingleFlightRefresh(lambda: outcomes.pop(0))
    client = HTTPClient(
        Scripted([401, 401, 200]),
        retry=RetryPolicy(max_retries=0),
        clock=clock,
        sleep=clock.sleep,
    )
    assert client.get("https://crm.example.com/x", auth=auth).status_code == 401
    assert client.get("https://crm.example.com/x", auth=auth).status_code == 200
    assert outcomes == []


def test_a_call_refreshes_at_most_once(clock: FakeClock) -> None:
    """A call refreshes at most once."""
    calls: list[int] = []

    def refresh() -> bool:
        """Count one token refresh; it succeeds."""
        calls.append(1)
        return True

    auth = SingleFlightRefresh(refresh)
    client = HTTPClient(
        Scripted(default=401), retry=RetryPolicy(max_retries=3), clock=clock, sleep=clock.sleep
    )
    assert client.get("https://crm.example.com/x", auth=auth).status_code == 401
    assert calls == [1]


# ---------------------------------------------------------------------------
# Review: the breaker is settled once, from each host's final result
# ---------------------------------------------------------------------------


def test_a_call_that_ends_in_5xx_after_a_429_counts_as_a_failure(clock: FakeClock) -> None:
    # Each call: 429 (retried), then 503 until the deadline ends the retries.
    transport = Scripted([429, 503, 503] * 3, default=200)
    breakers = CircuitBreakerRegistry(failure_threshold=3, reset_timeout=30.0, clock=clock)
    client = HTTPClient(
        transport,
        retry=RetryPolicy(max_retries=5, deadline=2.0),
        breakers=breakers,
        clock=clock,
        sleep=clock.sleep,
        random=lambda: 1.0,
    )
    for _ in range(3):
        assert client.get("https://crm.example.com/x").status_code == 503
    assert breakers.get("crm.example.com").state is CircuitState.OPEN
    with pytest.raises(CircuitOpenError):
        client.get("https://crm.example.com/x")
    assert len(transport.calls) == 9


def test_a_call_that_ends_in_a_connection_error_after_a_429_counts_as_a_failure(
    clock: FakeClock,
) -> None:
    breakers = CircuitBreakerRegistry(failure_threshold=1, reset_timeout=30.0, clock=clock)
    client = HTTPClient(
        Scripted([429, 0]),
        retry=RetryPolicy(max_retries=1, deadline=5.0),
        breakers=breakers,
        clock=clock,
        sleep=clock.sleep,
        random=lambda: 0.0,
    )
    with pytest.raises(OSError):
        client.get("https://crm.example.com/x")
    assert breakers.get("crm.example.com").state is CircuitState.OPEN


def _half_open(breakers: CircuitBreakerRegistry, host: str, clock: FakeClock) -> None:
    """Open ``host``'s breaker, then let its cooldown pass."""
    breaker = breakers.get(host)
    breaker.record_failure(breaker.acquire())
    clock.now += breakers.reset_timeout
    assert _state(breaker) is CircuitState.HALF_OPEN


def test_a_refresh_during_a_half_open_trial_is_admitted_and_not_counted_twice(
    clock: FakeClock,
) -> None:
    # Outer trial: 401; the refresh calls the same host (token endpoint): 503;
    # the replay succeeds. The call counts once, as a success.
    transport = Scripted([401, 503, 200])
    breakers = CircuitBreakerRegistry(failure_threshold=1, reset_timeout=10.0, clock=clock)
    client = HTTPClient(transport, retry=RetryPolicy(max_retries=0), breakers=breakers, clock=clock)
    _half_open(breakers, "crm.example.com", clock)
    nested: list[int] = []

    def refresh() -> bool:
        nested.append(client.send("POST", "https://crm.example.com/token").status_code)
        return True

    response = client.get("https://crm.example.com/x", auth=SingleFlightRefresh(refresh))
    assert response.status_code == 200
    assert nested == [503]  # admitted inside the trial, not rejected as circuit-open
    assert breakers.get("crm.example.com").state is CircuitState.CLOSED


def test_a_401_does_not_settle_a_call_whose_replay_fails(clock: FakeClock) -> None:
    transport = Scripted([401, 200, 503])
    breakers = CircuitBreakerRegistry(failure_threshold=1, reset_timeout=10.0, clock=clock)
    client = HTTPClient(transport, retry=RetryPolicy(max_retries=0), breakers=breakers, clock=clock)

    def refresh() -> bool:
        return client.send("POST", "https://crm.example.com/token").status_code == 200

    response = client.get("https://crm.example.com/x", auth=SingleFlightRefresh(refresh))
    assert response.status_code == 503
    assert breakers.get("crm.example.com").state is CircuitState.OPEN


class Hosts:
    """Answers per host: a status, or a redirect location."""

    transport_errors: tuple[type[BaseException], ...] = (OSError,)

    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers = answers
        self.calls: list[str] = []

    def send(self, request: Request, *, timeout: float, max_bytes: int, sink: Any) -> Response:
        host = host_of(request.url)
        self.calls.append(host)
        answer = self.answers[host]
        if isinstance(answer, str):
            return Response(302, {"Location": answer}, b"", request.url)
        return Response(answer, {}, b"", request.url)


def test_a_redirect_to_a_host_with_an_open_breaker_is_refused(clock: FakeClock) -> None:
    transport = Hosts({"a.example.com": "https://b.example.com/x", "b.example.com": 200})
    breakers = CircuitBreakerRegistry(failure_threshold=1, reset_timeout=30.0, clock=clock)
    blocked = breakers.get("b.example.com")
    blocked.record_failure(blocked.acquire())
    client = HTTPClient(transport, retry=RetryPolicy(max_retries=0), breakers=breakers, clock=clock)
    with pytest.raises(CircuitOpenError) as err:
        client.get("https://a.example.com/start")
    assert err.value.host == "b.example.com"
    assert transport.calls == ["a.example.com"]  # nothing was sent to b
    assert breakers.get("a.example.com").state is CircuitState.CLOSED


def test_failures_reached_through_a_redirect_open_the_target_hosts_breaker(
    clock: FakeClock,
) -> None:
    transport = Hosts({"a.example.com": "https://b.example.com/x", "b.example.com": 503})
    breakers = CircuitBreakerRegistry(failure_threshold=2, reset_timeout=30.0, clock=clock)
    client = HTTPClient(transport, retry=RetryPolicy(max_retries=0), breakers=breakers, clock=clock)
    for _ in range(2):
        assert client.get("https://a.example.com/start").status_code == 503
    assert breakers.get("b.example.com").state is CircuitState.OPEN
    assert breakers.get("a.example.com").state is CircuitState.CLOSED  # it answered a redirect
    assert breakers.get("a.example.com").failures == 0


class Deferring:
    """Answers ``status`` with ``Retry-After: 3600`` (past any test deadline)."""

    transport_errors: tuple[type[BaseException], ...] = (OSError,)

    def __init__(self, status: int) -> None:
        self.status = status
        self.calls = 0

    def send(self, request: Request, *, timeout: float, max_bytes: int, sink: Any) -> Response:
        self.calls += 1
        return Response(self.status, {"Retry-After": "3600"}, b"", request.url)


def _deferring_client(transport: Deferring, breakers: CircuitBreakerRegistry, clock: Any) -> Any:
    return HTTPClient(
        transport, retry=RetryPolicy(max_retries=2, deadline=5.0), breakers=breakers, clock=clock
    )


def test_repeated_deferred_503s_open_the_breaker(clock: FakeClock) -> None:
    from ml_http import RateLimitDeferredError

    breakers = CircuitBreakerRegistry(failure_threshold=3, reset_timeout=30.0, clock=clock)
    client = _deferring_client(Deferring(503), breakers, clock)
    for _ in range(3):
        with pytest.raises(RateLimitDeferredError):
            client.get("https://crm.example.com/x")
    assert breakers.get("crm.example.com").state is CircuitState.OPEN


def test_a_deferred_503_during_a_half_open_trial_reopens_the_breaker(clock: FakeClock) -> None:
    from ml_http import RateLimitDeferredError

    breakers = CircuitBreakerRegistry(failure_threshold=1, reset_timeout=10.0, clock=clock)
    _half_open(breakers, "crm.example.com", clock)
    with pytest.raises(RateLimitDeferredError):
        _deferring_client(Deferring(503), breakers, clock).get("https://crm.example.com/x")
    assert breakers.get("crm.example.com").state is CircuitState.OPEN


def test_a_deferred_429_is_a_success(clock: FakeClock) -> None:
    from ml_http import RateLimitDeferredError

    breakers = CircuitBreakerRegistry(failure_threshold=1, reset_timeout=10.0, clock=clock)
    _half_open(breakers, "crm.example.com", clock)
    with pytest.raises(RateLimitDeferredError):
        _deferring_client(Deferring(429), breakers, clock).get("https://crm.example.com/x")
    assert breakers.get("crm.example.com").state is CircuitState.CLOSED
