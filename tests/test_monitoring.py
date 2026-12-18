"""Tests for score drift and time-safe outcome accounting."""

from datetime import UTC, datetime, timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st
from ml_delivery.monitoring import Observation, Outcome, monitor

DAY = timedelta(days=1)
T = datetime(2025, 1, 1, tzinfo=UTC)


def point(day: int, score: float) -> Observation:
    time = T + day * DAY
    return Observation(key="secret", scored_at=time, mature_at=time + 2 * DAY, score=score)


def label(day: int, available: int, actual: int) -> Outcome:
    return Outcome(
        key="secret", scored_at=T + day * DAY, recorded_at=T + available * DAY, actual=actual
    )


REFERENCE = (point(-2, 0.0), point(-1, 0.4))
CURRENT = (point(0, 0.2), point(1, 0.3), point(2, 1.0), point(3, 0.9))
LABELS = (label(0, 5, 0), label(2, 4, 1), label(3, 4, 0))


@given(st.permutations(CURRENT), st.permutations(LABELS))
def test_time_safe_join(points: list[Observation], labels: list[Outcome]) -> None:
    result = monitor(REFERENCE, tuple(points), tuple(labels), as_of=T + 4 * DAY)
    assert (result.matched, result.missing, result.immature) == (1, 2, 1)
    assert result.total_variation == 1
    assert result.brier == 0
    assert [band.current for band in result.bands] == [0, 2, 0, 0, 2]
    assert result.bands[1].observed_rate is None
    assert result.bands[4].observed_rate == result.bands[4].mean_score == 1
    assert "secret" not in result.model_dump_json()
    assert result == monitor(REFERENCE, CURRENT, LABELS[1:], as_of=T + 4 * DAY)


def test_catch_up_and_no_labels() -> None:
    result = monitor(REFERENCE, CURRENT, LABELS, as_of=T + 5 * DAY)
    assert result.brier == pytest.approx((0.04 + 0.81) / 3)
    assert result.bands[4].observed_rate == 0.5
    assert result.bands[4].mean_score == pytest.approx(0.95)
    assert result.bands[1].mean_score == 0.2
    empty = monitor(REFERENCE, CURRENT, (), as_of=T + 5 * DAY)
    assert empty.brier is None and empty.missing == 4


def test_bad_inputs_fail_closed() -> None:
    for ref, rows, labels in (
        ((), CURRENT, LABELS),
        (REFERENCE, (), ()),
        (REFERENCE, CURRENT * 2, LABELS),
        (REFERENCE, CURRENT, LABELS * 2),
        (REFERENCE, CURRENT, (label(7, 9, 1),)),
        (REFERENCE, CURRENT, (label(1, 0, 0),)),
        (CURRENT, REFERENCE, ()),
        (REFERENCE, (point(6, 0.5),), ()),
    ):
        with pytest.raises(ValueError):
            monitor(ref, rows, labels, as_of=T + 5 * DAY)
    with pytest.raises(ValueError):
        point(1, float("nan"))
    with pytest.raises(ValueError):
        label(1, 2, 2)


@pytest.mark.parametrize(
    ("row", "field"),
    [(CURRENT[0], "mature_at"), (LABELS[0], "recorded_at"), (LABELS[0], "scored_at")],
)
def test_reject_submicrosecond_score_and_label_times(
    row: Observation | Outcome, field: str
) -> None:
    stamp = row.model_dump(mode="json")[field]
    raw = row.model_dump_json().replace(
        f'"{field}":"{stamp}"', f'"{field}":"{stamp[:-1]}.0000009Z"'
    )
    with pytest.raises(ValueError, match="six fractional digits"):
        type(row).model_validate_json(raw)
