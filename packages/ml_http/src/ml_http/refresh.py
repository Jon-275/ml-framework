"""Single-flight token refresh: concurrent 401s refresh once.

Each call reads :attr:`SingleFlightRefresh.generation` before it sends a
request. On a 401 it calls :meth:`SingleFlightRefresh.refresh` with that
generation:

* a refresh already succeeded since the request was sent (the generation
  moved on): the call just replays with the new token;
* a refresh is in flight: the call waits for it and shares its result;
* otherwise this call refreshes, and every 401 that arrives meanwhile waits
  for it.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

__all__ = ["SingleFlightRefresh"]


class _Flight:
    """A refresh in progress: ``done`` is set when it finishes, ``ok`` says whether it worked."""

    def __init__(self) -> None:
        """Start an unfinished, not-yet-successful flight."""
        self.done = threading.Event()
        self.ok = False


class SingleFlightRefresh:
    """Wraps a ``refresh() -> bool`` so concurrent callers share one refresh."""

    def __init__(self, refresh: Callable[[], bool]) -> None:
        """Wrap ``refresh``, which returns True when a new token is in place."""
        self._refresh = refresh
        self._lock = threading.Lock()
        self._generation = 0
        self._flight: _Flight | None = None

    @property
    def generation(self) -> int:
        """Bumped after every successful refresh; read it before sending a request."""
        with self._lock:
            return self._generation

    def refresh(self, seen_generation: int) -> bool:
        """Refresh unless another caller already did (or is doing it) since ``seen_generation``.

        Returns True when the caller should replay its request with the
        current token. An exception from the wrapped refresh propagates to
        the caller that ran it; callers waiting on it get False.
        """
        with self._lock:
            if self._generation != seen_generation:
                return True
            flight = self._flight
            leader = flight is None
            if flight is None:
                flight = self._flight = _Flight()
        if not leader:
            flight.done.wait()
            return flight.ok
        ok = False
        try:
            ok = bool(self._refresh())
        finally:
            with self._lock:
                if ok:
                    self._generation += 1
                self._flight = None
            flight.ok = ok
            flight.done.set()
        return ok
