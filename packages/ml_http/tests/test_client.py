"""The shared HTTP client against local fake servers.

Covers https-only egress (loopback excepted), every redirect hop checked,
bounded response sizes, ``Retry-After`` within and beyond the deadline, and
5xx retries that end at the deadline. Waits use an injected clock, so nothing
sleeps for real.
"""

from __future__ import annotations

import io
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import pytest
from ml_http import (
    ConnectionFailedError,
    DeadlineExceededError,
    HTTPClient,
    HTTPClientError,
    InsecureURLError,
    RateLimitDeferredError,
    RedirectRefusedError,
    ResponseTooLargeError,
    RetryPolicy,
    TooManyRedirectsError,
    UrllibTransport,
    is_secure_url,
)

if TYPE_CHECKING:
    from packages.ml_http.tests.conftest import FakeClock, FakeServers


def _client(servers: FakeServers, clock: FakeClock, **kwargs: Any) -> HTTPClient[Any]:
    retry = kwargs.pop("retry", RetryPolicy(max_retries=3, deadline=10.0))
    return HTTPClient(
        UrllibTransport(ssl_context=servers.ssl_context),
        retry=retry,
        clock=clock,
        sleep=clock.sleep,
        random=lambda: 1.0,
        **kwargs,
    )


def _ok(body: bytes = b"ok") -> Any:
    return lambda handler, servers: (200, {"Content-Type": "text/plain"}, body)


def _redirect(target: Any) -> Any:
    def route(handler: Any, servers: FakeServers) -> tuple[int, dict[str, str], bytes]:
        location = target(servers) if callable(target) else target
        return 302, {"Location": location}, b""

    return route


# ---------------------------------------------------------------------------
# https only, loopback excepted
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("url", "secure"),
    [
        ("https://api.example.com/x", True),
        ("http://127.0.0.1:8080/x", True),
        ("http://localhost:1/", True),
        ("http://[::1]:9/", True),
        ("http://api.example.com/x", False),
        ("http://10.0.0.5/", False),
        ("http://localhost.evil.com/", False),
        ("http://127.0.0.1.nip.io/", False),
        ("ftp://files.example.com/", False),
        ("file:///etc/passwd", False),
        ("", False),
    ],
)
def test_only_https_or_loopback_http_is_secure(url: str, secure: bool) -> None:
    assert is_secure_url(url) is secure


def test_plain_http_to_a_remote_host_is_refused_before_any_connection(
    fake_servers: FakeServers, clock: FakeClock
) -> None:
    client = _client(fake_servers, clock)
    with pytest.raises(InsecureURLError) as err:
        client.get("http://example.invalid/data.json")
    assert err.value.code == "INSECURE_URL"
    assert isinstance(err.value, ValueError)  # callers that caught ValueError still do


def test_https_get_returns_the_body(fake_servers: FakeServers, clock: FakeClock) -> None:
    fake_servers.routes["/ok"] = _ok(b"hello")
    response = _client(fake_servers, clock).get(fake_servers.https_url + "/ok")
    assert (response.status_code, response.content) == (200, b"hello")
    assert response.url == fake_servers.https_url + "/ok"


# ---------------------------------------------------------------------------
# Redirects: every hop checked
# ---------------------------------------------------------------------------


def test_https_to_http_redirect_is_refused_and_nothing_reaches_the_http_host(
    fake_servers: FakeServers, clock: FakeClock
) -> None:
    fake_servers.routes["/down"] = _redirect(lambda s: s.http_url + "/ok")
    fake_servers.routes["/ok"] = _ok()
    with pytest.raises(RedirectRefusedError) as err:
        _client(fake_servers, clock).get(fake_servers.https_url + "/down")
    assert err.value.code == "REDIRECT_REFUSED"
    assert "http" in err.value.message
    assert fake_servers.http_seen == []  # the downgrade target never saw a request


def test_https_to_https_redirect_is_followed_for_public_downloads(
    fake_servers: FakeServers, clock: FakeClock
) -> None:
    fake_servers.routes["/moved"] = _redirect("/ok")
    fake_servers.routes["/ok"] = _ok(b"final")
    response = _client(fake_servers, clock).get(fake_servers.https_url + "/moved")
    assert response.content == b"final"
    assert response.url == fake_servers.https_url + "/ok"
    assert [path for _, path, _ in fake_servers.https_seen] == ["/moved", "/ok"]


def test_https_to_https_redirect_is_refused_on_a_credential_bearing_call(
    fake_servers: FakeServers, clock: FakeClock
) -> None:
    fake_servers.routes["/moved"] = _redirect("/ok")
    fake_servers.routes["/ok"] = _ok()
    with pytest.raises(RedirectRefusedError) as err:
        _client(fake_servers, clock).send(
            "POST",
            fake_servers.https_url + "/moved",
            data={"client_secret": "TOP-SECRET"},
            credentials=True,
        )
    assert err.value.status_code == 302
    assert [path for _, path, _ in fake_servers.https_seen] == ["/moved"]


def test_too_many_redirect_hops_are_refused(fake_servers: FakeServers, clock: FakeClock) -> None:
    fake_servers.routes["/loop"] = _redirect("/loop")
    with pytest.raises(TooManyRedirectsError) as err:
        _client(fake_servers, clock, max_redirects=3).get(fake_servers.https_url + "/loop")
    assert err.value.code == "TOO_MANY_REDIRECTS"
    assert len(fake_servers.https_seen) == 4  # the first request and three hops


def test_redirect_to_a_host_outside_the_allowlist_is_refused(
    fake_servers: FakeServers, clock: FakeClock
) -> None:
    other = fake_servers.https_url.replace("127.0.0.1", "localhost")
    fake_servers.routes["/away"] = _redirect(other + "/ok")
    fake_servers.routes["/ok"] = _ok()
    with pytest.raises(RedirectRefusedError):
        _client(fake_servers, clock).get(
            fake_servers.https_url + "/away", allowed_hosts={"127.0.0.1"}
        )
    assert [path for _, path, _ in fake_servers.https_seen] == ["/away"]


def test_a_cross_host_hop_drops_authorization(fake_servers: FakeServers, clock: FakeClock) -> None:
    other = fake_servers.https_url.replace("127.0.0.1", "localhost")
    fake_servers.routes["/away"] = _redirect(other + "/ok")
    fake_servers.routes["/ok"] = _ok()
    _client(fake_servers, clock).get(
        fake_servers.https_url + "/away", headers={"Authorization": "Bearer public-key"}
    )
    (_, _, first), (_, _, second) = fake_servers.https_seen
    assert "Authorization" in first and "Authorization" not in second


# ---------------------------------------------------------------------------
# Bounded response size
# ---------------------------------------------------------------------------


def test_an_oversized_body_with_content_length_is_refused(
    fake_servers: FakeServers, clock: FakeClock
) -> None:
    fake_servers.routes["/big"] = _ok(b"x" * 5000)
    with pytest.raises(ResponseTooLargeError) as err:
        _client(fake_servers, clock).get(fake_servers.https_url + "/big", max_bytes=1000)
    assert err.value.code == "RESPONSE_TOO_LARGE"


def test_an_oversized_streamed_body_is_cut_off(fake_servers: FakeServers, clock: FakeClock) -> None:
    fake_servers.routes["/stream"] = lambda h, s: (200, {"X-Stream": "1"}, b"y" * 5000)
    with pytest.raises(ResponseTooLargeError):
        _client(fake_servers, clock).get(fake_servers.https_url + "/stream", max_bytes=1000)


def _short_body(handler: Any, servers: FakeServers) -> tuple[int, dict[str, str], bytes]:
    """Promise 100 bytes, send 10, close the connection."""
    return 200, {"Content-Length": "100", "Connection": "close"}, b"x" * 10


@pytest.mark.parametrize("streamed", [False, True], ids=["kept", "sink"])
def test_a_body_shorter_than_its_content_length_is_a_connection_error(
    fake_servers: FakeServers, clock: FakeClock, streamed: bool
) -> None:
    fake_servers.routes["/short"] = _short_body
    sink = io.BytesIO()
    with pytest.raises(ConnectionFailedError) as err:
        _client(fake_servers, clock, retry=RetryPolicy(max_retries=0)).get(
            fake_servers.https_url + "/short", sink=sink.write if streamed else None
        )
    assert err.value.code == "CONNECTION_FAILED"
    assert "100" in err.value.message and "10" in err.value.message


def _short_then_full(handler: Any, servers: FakeServers) -> tuple[int, dict[str, str], bytes]:
    if servers.hit("/flaky") == 0:
        return _short_body(handler, servers)
    return 200, {}, b"x" * 100


def test_a_short_body_is_retried_for_an_idempotent_request(
    fake_servers: FakeServers, clock: FakeClock
) -> None:
    fake_servers.routes["/flaky"] = _short_then_full
    response = _client(fake_servers, clock).get(fake_servers.https_url + "/flaky")
    assert response.content == b"x" * 100
    assert len(fake_servers.https_seen) == 2
    assert len(clock.sleeps) == 1  # the normal backoff


def test_a_short_body_is_not_retried_once_bytes_reached_the_sink(
    fake_servers: FakeServers, clock: FakeClock
) -> None:
    fake_servers.routes["/flaky"] = _short_then_full
    sink = io.BytesIO()
    with pytest.raises(ConnectionFailedError):
        _client(fake_servers, clock).get(fake_servers.https_url + "/flaky", sink=sink.write)
    assert len(fake_servers.https_seen) == 1
    assert sink.getvalue() == b"x" * 10


def test_a_short_body_is_not_retried_for_a_post(
    fake_servers: FakeServers, clock: FakeClock
) -> None:
    fake_servers.routes["/flaky"] = _short_then_full
    with pytest.raises(ConnectionFailedError):
        _client(fake_servers, clock).send("POST", fake_servers.https_url + "/flaky")
    assert len(fake_servers.https_seen) == 1


def test_a_head_response_keeps_its_content_length(
    fake_servers: FakeServers, clock: FakeClock
) -> None:
    fake_servers.routes["/file"] = _ok(b"z" * 300)
    response = _client(fake_servers, clock).send("HEAD", fake_servers.https_url + "/file")
    assert response.status_code == 200 and response.content == b""


def test_a_download_streams_into_a_sink_within_the_bound(
    fake_servers: FakeServers, clock: FakeClock
) -> None:
    fake_servers.routes["/file"] = _ok(b"z" * 3000)
    sink = io.BytesIO()
    response = _client(fake_servers, clock).get(
        fake_servers.https_url + "/file", sink=sink.write, max_bytes=3000
    )
    assert response.status_code == 200 and response.content == b""
    assert sink.getvalue() == b"z" * 3000
    with pytest.raises(ResponseTooLargeError):
        _client(fake_servers, clock).get(
            fake_servers.https_url + "/file", sink=io.BytesIO().write, max_bytes=2999
        )


# ---------------------------------------------------------------------------
# Retry-After, backoff and the per-call deadline
# ---------------------------------------------------------------------------


def _throttle_once(seconds: str) -> Any:
    def route(handler: Any, servers: FakeServers) -> tuple[int, dict[str, str], bytes]:
        if servers.hit("/throttled") == 0:
            return 429, {"Retry-After": seconds}, b"slow down"
        return 200, {}, b"done"

    return route


def test_retry_after_within_the_deadline_is_honoured(
    fake_servers: FakeServers, clock: FakeClock
) -> None:
    fake_servers.routes["/throttled"] = _throttle_once("2")
    response = _client(fake_servers, clock).get(fake_servers.https_url + "/throttled")
    assert response.content == b"done"
    assert clock.sleeps == [2.0]


def test_retry_after_beyond_the_deadline_is_deferred_without_sleeping(
    fake_servers: FakeServers, clock: FakeClock
) -> None:
    fake_servers.routes["/throttled"] = _throttle_once("3600")
    with pytest.raises(RateLimitDeferredError) as err:
        _client(fake_servers, clock).get(fake_servers.https_url + "/throttled")
    assert err.value.code == "RATE_LIMIT_DEFERRED"
    assert err.value.retryable is True
    assert err.value.wait == 3600.0
    assert err.value.retry_at > datetime.now(UTC)
    assert clock.sleeps == []
    assert len(fake_servers.https_seen) == 1


def test_5xx_retries_use_capped_full_jitter_backoff_and_end_at_the_deadline(
    fake_servers: FakeServers, clock: FakeClock
) -> None:
    fake_servers.routes["/busy"] = lambda h, s: (503, {}, b"busy")
    client = _client(
        fake_servers, clock, retry=RetryPolicy(max_retries=10, deadline=1.0, backoff_base=0.5)
    )
    response = client.get(fake_servers.https_url + "/busy")
    assert response.status_code == 503  # the last answer, once retrying would pass the deadline
    assert clock.sleeps == [0.5]  # the next wait (1.0 s) would pass the 1 s deadline
    assert len(fake_servers.https_seen) == 2


def test_backoff_is_exponential_and_capped(fake_servers: FakeServers, clock: FakeClock) -> None:
    fake_servers.routes["/busy"] = lambda h, s: (503, {}, b"busy")
    policy = RetryPolicy(max_retries=6, deadline=1000.0, backoff_base=0.5, backoff_cap=4.0)
    _client(fake_servers, clock, retry=policy).get(fake_servers.https_url + "/busy")
    assert clock.sleeps == [0.5, 1.0, 2.0, 4.0, 4.0, 4.0]


def test_a_post_is_not_replayed_after_a_5xx(fake_servers: FakeServers, clock: FakeClock) -> None:
    fake_servers.routes["/create"] = lambda h, s: (503, {}, b"busy")
    response = _client(fake_servers, clock).send("POST", fake_servers.https_url + "/create")
    assert response.status_code == 503
    assert len(fake_servers.https_seen) == 1


def test_no_request_starts_after_the_deadline(fake_servers: FakeServers, clock: FakeClock) -> None:
    fake_servers.routes["/ok"] = _ok()

    def slow_slot() -> None:
        clock.now += 60.0  # a throttle wait used up the whole budget

    with pytest.raises(DeadlineExceededError) as err:
        _client(fake_servers, clock).get(fake_servers.https_url + "/ok", before_attempt=slow_slot)
    assert err.value.code == "DEADLINE_EXCEEDED"
    assert fake_servers.https_seen == []


def test_each_request_timeout_is_cut_to_the_time_left(clock: FakeClock) -> None:
    timeouts: list[float] = []

    class Recorder:
        transport_errors: tuple[type[BaseException], ...] = (OSError,)

        def send(self, request: Any, *, timeout: float, max_bytes: int, sink: Any) -> Any:
            timeouts.append(timeout)
            from ml_http import Response

            status = 429 if len(timeouts) == 1 else 200
            return Response(status, {"Retry-After": "7"}, b"", request.url)

    client = HTTPClient(
        Recorder(), retry=RetryPolicy(deadline=10.0), timeout=45.0, clock=clock, sleep=clock.sleep
    )
    client.get("https://example.com/x")
    assert timeouts == [10.0, 3.0]


def test_connection_failures_are_typed_and_retryable(clock: FakeClock) -> None:
    client = HTTPClient(
        UrllibTransport(),
        retry=RetryPolicy(max_retries=1, deadline=5.0),
        clock=clock,
        sleep=clock.sleep,
        random=lambda: 0.0,
    )
    with pytest.raises(ConnectionFailedError) as err:
        client.get("http://127.0.0.1:9/nothing-listens-here", timeout=0.5)
    assert err.value.code == "CONNECTION_FAILED"
    assert err.value.retryable is True
    assert isinstance(err.value, HTTPClientError) and isinstance(err.value, OSError)
    assert len(clock.sleeps) == 1  # retried once (GET), then reported


def test_error_messages_never_carry_the_query_string(clock: FakeClock) -> None:
    client = HTTPClient(UrllibTransport(), retry=RetryPolicy(max_retries=0), clock=clock)
    with pytest.raises(ConnectionFailedError) as err:
        client.get("http://127.0.0.1:9/search?api_key=SECRET", timeout=0.5)
    assert "SECRET" not in str(err.value)
