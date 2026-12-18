"""The one retraining policy: validation, bounded backoff and notices (INT-10)."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

import pytest
from ml_contracts import LogNotifier, RetrainingConfig, RetrainingNotice
from ml_contracts.retraining import deliver
from pydantic import ValidationError


def test_defaults_are_a_gate_bounded_retries_and_a_lease() -> None:
    """The defaults gate on 100 new labels, retry three times and lease for 15 minutes."""
    config = RetrainingConfig()
    assert config.min_samples == 100
    assert config.max_attempts == 3
    assert config.lease_seconds == 900
    assert RetrainingConfig.model_validate_json(config.model_dump_json()) == config


@pytest.mark.parametrize(
    "bad",
    [
        {"min_samples": -1},
        {"max_attempts": 0},
        {"max_attempts": 11},
        {"backoff_initial_seconds": 0},
        {"backoff_multiplier": 0.5},
        {"backoff_jitter": 1.0},
        {"lease_seconds": 1},
        {"backoff_initial_seconds": 120, "backoff_max_seconds": 60},
        {"unknown": 1},
    ],
)
def test_invalid_settings_are_rejected(bad: dict[str, object]) -> None:
    """Every bound is enforced, and an unknown setting is an error, not ignored."""
    with pytest.raises(ValidationError):
        RetrainingConfig.model_validate(bad)


def test_backoff_grows_exponentially_and_stops_at_the_ceiling() -> None:
    """Without jitter the delays are initial * multiplier ** (n - 1), capped."""
    config = RetrainingConfig(
        backoff_initial_seconds=60, backoff_multiplier=2, backoff_max_seconds=300, backoff_jitter=0
    )
    assert [config.backoff_seconds(n, 0.5) for n in range(1, 6)] == [60, 120, 240, 300, 300]
    # A huge attempt number does not overflow.
    assert config.backoff_seconds(10_000, 0.0) == 300


def test_jitter_shortens_the_delay_but_never_to_zero() -> None:
    """The delay lies in [d * (1 - jitter), d], so a retry is never hot."""
    config = RetrainingConfig(backoff_initial_seconds=60, backoff_jitter=0.5)
    assert config.backoff_seconds(1, 0.0) == 60
    assert config.backoff_seconds(1, 0.999999) == pytest.approx(30, abs=1e-3)
    assert all(config.backoff_seconds(1, d / 100) > 0 for d in range(100))
    with pytest.raises(ValueError):
        config.backoff_seconds(0, 0.0)
    with pytest.raises(ValueError):
        config.backoff_seconds(1, 1.0)


def test_a_skip_or_failure_needs_a_code() -> None:
    """A notice that is not a completion always says why."""
    with pytest.raises(ValidationError, match="need a code"):
        RetrainingNotice(event="failed", job_id="j", message="boom")
    with pytest.raises(ValidationError, match="no next attempt"):
        RetrainingNotice(
            event="failed",
            code="train_failed",
            job_id="j",
            message="boom",
            next_attempt_at=datetime(2026, 1, 1, tzinfo=UTC),
        )


def test_log_notifier_logs_failures_as_errors(caplog: pytest.LogCaptureFixture) -> None:
    """The default notifier makes a failure visible in the logs with its code."""
    notice = RetrainingNotice(
        event="failed", code="attempts_exhausted", job_id="daily", attempt=3, message="boom"
    )
    with caplog.at_level(logging.INFO, logger="ml_contracts.retraining"):
        LogNotifier().notify(notice)
    assert caplog.records[-1].levelno == logging.ERROR
    assert "attempts_exhausted" in caplog.text and "daily" in caplog.text


def test_a_broken_notifier_is_reported_not_raised(caplog: pytest.LogCaptureFixture) -> None:
    """``deliver`` returns the notifier's error and logs it."""

    class Broken:
        """A notifier whose channel is down."""

        def notify(self, notice: RetrainingNotice) -> None:
            """Fail like an unreachable mail server."""
            raise ConnectionError("smtp down")

    notice = RetrainingNotice(event="skipped", code="min_samples", job_id="j", message="few")
    with caplog.at_level(logging.ERROR, logger="ml_contracts.retraining"):
        assert deliver(Broken(), notice) == "ConnectionError: smtp down"
    assert "smtp down" in caplog.text
