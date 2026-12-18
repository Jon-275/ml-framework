"""The call deadline bounds reading the response body, not only starting requests."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import pytest
from ml_http import DeadlineExceededError, HTTPClient, Request, Response, RetryPolicy
from ml_http.transport import read_bounded


def test_a_body_still_arriving_after_the_deadline_is_cut_off() -> None:
    """A body still arriving after the deadline is cut off."""
    deadline = time.monotonic() + 0.05
    sent: list[int] = []

    def trickle(size: int) -> bytes:
        """Return one small chunk after a pause (a slow server)."""
        time.sleep(0.03)  # each chunk arrives well within a socket timeout
        sent.append(1)
        return b"x" * 10

    with pytest.raises(DeadlineExceededError, match="deadline"):
        read_bounded(
            trickle, url="https://x.test/f", max_bytes=10_000, declared=None, deadline=deadline
        )
    assert len(sent) < 10  # stopped soon after the deadline, not at the size bound


def test_no_deadline_reads_the_whole_body() -> None:
    """No deadline reads the whole body."""
    read = iter([b"a" * 10, b"b" * 10, b""])
    body = read_bounded(lambda n: next(read), url="u", max_bytes=100, declared=None)
    assert body == b"a" * 10 + b"b" * 10


def test_a_passed_deadline_stops_the_read() -> None:
    """A passed deadline stops the read."""
    read = iter([b"a" * 10, b"b" * 10, b""])
    with pytest.raises(DeadlineExceededError) as err:
        read_bounded(
            lambda n: next(read),
            url="https://x.test/f",
            max_bytes=100,
            declared=None,
            deadline=time.monotonic() - 1,
        )
    assert err.value.code == "DEADLINE_EXCEEDED"


class Recording:
    """A transport that records each request's time budget."""

    transport_errors: tuple[type[BaseException], ...] = (OSError,)

    def __init__(self) -> None:
        """Set up the fake's state."""
        self.budgets: list[float | None] = []

    def send(
        self,
        request: Request,
        *,
        timeout: float,
        max_bytes: int,
        sink: Callable[[bytes], object] | None,
    ) -> Response:
        """Record the request's time budget and answer 200."""
        self.budgets.append(request.time_budget)
        return Response(200, {}, b"{}", request.url)


def test_the_client_gives_each_request_the_time_left(clock: Any) -> None:
    """The client gives each request the time left."""
    transport = Recording()
    client = HTTPClient(transport, retry=RetryPolicy(deadline=90.0), timeout=30.0, clock=clock)
    client.send("GET", "https://x.test/f")
    assert transport.budgets == [90.0]  # the body may take the call's remaining time


def test_a_waits_only_deadline_gives_no_body_budget(clock: Any) -> None:
    """A waits only deadline gives no body budget."""
    transport = Recording()
    policy = RetryPolicy(deadline=60.0, deadline_bounds_requests=False)
    HTTPClient(transport, retry=policy, timeout=30.0, clock=clock).send("GET", "https://x.test/f")
    assert transport.budgets == [None]  # the CRM's retry_deadline bounds only the waits
