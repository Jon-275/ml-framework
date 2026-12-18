"""The one minimum-interval spacer for outbound requests.

Used by the government-data CLI adapter (``gtm_models.gov_data_adapter``,
one call every 2 s by default) and by SEC downloads
(``gtm_adapters._public_http``, SEC's fair-access limit of 10 per second).
Inbound per-key limits (``gtm_models.serving_limits``) and CRM call budgets
(``gtm_models.crm_auth``) do a different job and live with their callers.

The clock is ``time.monotonic`` and the wait is ``time.sleep``, looked up on
each call, so a test that patches the ``time`` module controls them.
"""

from __future__ import annotations

import math
import threading
import time

from .errors import DeadlineExceededError


class MinIntervalLimiter:
    """Thread-safe spacer: call starts are at least ``interval`` seconds apart.

    Each caller reserves the next free slot under a lock and then sleeps
    outside it, so a sleeping caller never blocks others from reserving or
    asking. With a deadline (a ``time.monotonic()`` value) a slot that would
    start after it is refused at once: nothing is slept and nothing is
    reserved, so a queue longer than the caller's budget fails fast instead
    of sleeping through the deadline.
    """

    def __init__(self, interval: float, *, name: str = "") -> None:
        """Allow one call start per ``interval`` seconds.

        Args:
            interval: seconds between call starts; ``0`` never waits.
            name: what is being spaced (for example ``"SEC"``), used in the
                :class:`~ml_http.DeadlineExceededError` message.

        Raises:
            ValueError: ``interval`` is negative or not finite.
        """
        if not math.isfinite(interval) or interval < 0:
            raise ValueError("the interval must be a finite number of seconds, at least 0")
        self.interval = interval
        self.name = name
        self._last_slot = -math.inf
        self._lock = threading.Lock()

    def _reserve(self, deadline: float | None) -> tuple[float, float] | None:
        """Reserve the next slot; return ``(now, slot)``, or ``None`` past ``deadline``."""
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._last_slot + self.interval)
            if deadline is not None and slot > deadline:
                return None
            self._last_slot = slot
        return now, slot

    def try_acquire(self, deadline: float | None = None) -> bool:
        """Wait for the next slot and return ``True``.

        Returns ``False`` at once, with nothing slept or reserved, when the
        slot is past ``deadline``.
        """
        reserved = self._reserve(deadline)
        if reserved is None:
            return False
        now, slot = reserved
        if slot > now:
            time.sleep(slot - now)
        return True

    def wait(self, deadline: float | None = None) -> None:
        """Wait for the next slot.

        Raises:
            DeadlineExceededError: the next free slot is past ``deadline``;
                nothing was slept or reserved.
        """
        if not self.try_acquire(deadline):
            label = f"{self.name} request" if self.name else "request"
            raise DeadlineExceededError(
                f"the next {label} slot is {self.seconds_until_available():.1f}s away, past "
                "the download deadline; not waiting for it"
            )

    def seconds_until_available(self) -> float:
        """How long :meth:`try_acquire` would wait if called now (0 when a slot is free)."""
        with self._lock:
            wait = self._last_slot + self.interval - time.monotonic()
        return max(wait, 0.0)

    def allow(self) -> bool:
        """Take a slot only if one is free now; never waits."""
        with self._lock:
            now = time.monotonic()
            if now - self._last_slot >= self.interval:
                self._last_slot = now
                return True
            return False
