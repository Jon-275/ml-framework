"""Circuit breakers, one per host.

A breaker counts *calls* that failed (a connection failure, or a 5xx after
the call's own retries), not individual attempts, so the retry policy runs
inside one call and the breaker protects across calls: after
``failure_threshold`` failed calls in a row, further calls to that host fail
fast with :class:`~ml_http.errors.CircuitOpenError` and never reach the
network. After ``reset_timeout`` seconds the breaker is half-open and lets
``half_open_max_calls`` trial calls through; a trial that succeeds closes
it, one that fails opens it for another ``reset_timeout``.

Any response below 500 counts as a success: a 4xx or a 429 means the host is
up. Everything is guarded by one lock per breaker, so a breaker can be
shared between threads.
"""

from __future__ import annotations

import enum
import threading
import time
from collections.abc import Callable

from .errors import CircuitOpenError

__all__ = [
    "DEFAULT_FAILURE_THRESHOLD",
    "DEFAULT_HALF_OPEN_MAX_CALLS",
    "DEFAULT_RESET_TIMEOUT",
    "CircuitBreaker",
    "CircuitBreakerRegistry",
    "CircuitState",
]

#: Failed calls in a row that open a host's breaker.
DEFAULT_FAILURE_THRESHOLD = 5
#: Seconds a breaker stays open before a trial call is allowed.
DEFAULT_RESET_TIMEOUT = 30.0
#: Trial calls allowed at once while half-open.
DEFAULT_HALF_OPEN_MAX_CALLS = 1


class CircuitState(enum.Enum):
    """A breaker's state."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


def _validate(failure_threshold: int, reset_timeout: float, half_open_max_calls: int) -> None:
    """Raise ``ValueError`` unless the breaker settings are usable."""
    if failure_threshold < 1:
        raise ValueError("failure_threshold must be at least 1")
    if not reset_timeout > 0:
        raise ValueError("reset_timeout must be a positive number of seconds")
    if half_open_max_calls < 1:
        raise ValueError("half_open_max_calls must be at least 1")


class CircuitBreaker:
    """A thread-safe closed / open / half-open breaker for one host.

    Use it as ``trial = breaker.acquire()`` before a call, then exactly one
    of ``record_success(trial)``, ``record_failure(trial)`` or
    ``release(trial)`` (the call proved nothing about the host) after it.
    """

    def __init__(
        self,
        host: str,
        *,
        failure_threshold: int = DEFAULT_FAILURE_THRESHOLD,
        reset_timeout: float = DEFAULT_RESET_TIMEOUT,
        half_open_max_calls: int = DEFAULT_HALF_OPEN_MAX_CALLS,
        clock: Callable[[], float] | None = None,
    ) -> None:
        """Create a closed breaker; ``clock`` returns monotonic seconds."""
        _validate(failure_threshold, reset_timeout, half_open_max_calls)
        self.host = host
        self.failure_threshold = failure_threshold
        self.reset_timeout = reset_timeout
        self.half_open_max_calls = half_open_max_calls
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._state = CircuitState.CLOSED
        self._failures = 0
        self._opened_at = 0.0
        self._trials = 0

    def _refresh(self) -> None:
        """Move an open breaker to half-open once the cooldown has passed (lock held)."""
        if (
            self._state is CircuitState.OPEN
            and self._clock() - self._opened_at >= self.reset_timeout
        ):
            self._state = CircuitState.HALF_OPEN
            self._trials = 0

    @property
    def state(self) -> CircuitState:
        """The current state (an open breaker past its cooldown reads as half-open)."""
        with self._lock:
            self._refresh()
            return self._state

    @property
    def failures(self) -> int:
        """Failed calls counted since the breaker last closed."""
        with self._lock:
            return self._failures

    def acquire(self) -> bool:
        """Admit one call; return True when it is a half-open trial.

        Raises:
            CircuitOpenError: the breaker is open, or half-open with every
                trial slot taken.
        """
        with self._lock:
            self._refresh()
            if self._state is CircuitState.CLOSED:
                return False
            if self._state is CircuitState.OPEN:
                wait = max(0.0, self.reset_timeout - (self._clock() - self._opened_at))
                raise CircuitOpenError(
                    f"circuit open for {self.host}: {self._failures} failed call(s) in a row; "
                    f"not sending for another {wait:.1f}s",
                    host=self.host,
                    retry_after=wait,
                )
            if self._trials >= self.half_open_max_calls:
                raise CircuitOpenError(
                    f"circuit half-open for {self.host}: a trial call is in flight; "
                    "not sending until it settles",
                    host=self.host,
                    retry_after=0.0,
                )
            self._trials += 1
            return True

    def _end_trial(self, trial: bool) -> None:
        """Free the half-open trial slot this call held, if it held one (caller holds the lock)."""
        if trial and self._trials:
            self._trials -= 1

    def record_success(self, trial: bool) -> None:
        """The host answered: close the breaker and reset the count."""
        with self._lock:
            self._end_trial(trial)
            self._state = CircuitState.CLOSED
            self._failures = 0

    def record_failure(self, trial: bool) -> None:
        """The call failed: count it, opening the breaker at the threshold or on a trial."""
        with self._lock:
            self._end_trial(trial)
            self._refresh()
            if trial or self._state is CircuitState.HALF_OPEN:
                self._open()
            elif self._state is CircuitState.CLOSED:
                self._failures += 1
                if self._failures >= self.failure_threshold:
                    self._open()

    def release(self, trial: bool) -> None:
        """The call ended without evidence either way (for example it was never sent)."""
        with self._lock:
            self._end_trial(trial)

    def _open(self) -> None:
        """Open the breaker now and start its reset timer (caller holds the lock)."""
        self._state = CircuitState.OPEN
        self._opened_at = self._clock()
        self._trials = 0


class CircuitBreakerRegistry:
    """One :class:`CircuitBreaker` per host, created on first use with shared settings."""

    def __init__(
        self,
        *,
        failure_threshold: int = DEFAULT_FAILURE_THRESHOLD,
        reset_timeout: float = DEFAULT_RESET_TIMEOUT,
        half_open_max_calls: int = DEFAULT_HALF_OPEN_MAX_CALLS,
        clock: Callable[[], float] | None = None,
    ) -> None:
        """Create an empty registry; every breaker it makes uses these settings."""
        _validate(failure_threshold, reset_timeout, half_open_max_calls)
        self.failure_threshold = failure_threshold
        self.reset_timeout = reset_timeout
        self.half_open_max_calls = half_open_max_calls
        self._clock = clock
        self._lock = threading.Lock()
        self._breakers: dict[str, CircuitBreaker] = {}

    def get(self, host: str) -> CircuitBreaker:
        """The breaker for ``host`` (lower-cased), created closed if new."""
        key = host.lower()
        with self._lock:
            breaker = self._breakers.get(key)
            if breaker is None:
                breaker = CircuitBreaker(
                    key,
                    failure_threshold=self.failure_threshold,
                    reset_timeout=self.reset_timeout,
                    half_open_max_calls=self.half_open_max_calls,
                    clock=self._clock,
                )
                self._breakers[key] = breaker
            return breaker
