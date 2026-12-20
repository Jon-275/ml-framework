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


def test_delivery_preserves_previous_types_and_digest() -> None:
    from ml_delivery import monitoring as old
    from ml_framework import monitoring as engine

    for name in ("Observation", "Outcome", "Band", "Diagnostics", "monitor"):
        assert getattr(old, name) is getattr(engine, name)
    prior = old.monitor(REFERENCE, CURRENT, LABELS, as_of=T + 5 * DAY)
    assert prior.digest() == "4ea64db9dca6515adaab542d7a1c4f5466ee0d19d3e6630c9f0842c08aed214b"
    assert engine.Diagnostics.model_validate_json(prior.model_dump_json()) == prior


def test_single_window_counts_at_band_boundaries() -> None:
    from ml_framework.monitoring import summarize

    rows = tuple(point(i, s) for i, s in enumerate((0.0, 0.2, 0.4, 0.6, 0.8, 1.0)))
    actual = tuple(label(i, i + 1, n) for i, n in enumerate((0, 1, 0, 1, 1, 0)))
    result = summarize(rows, actual[::-1], as_of=T + 7 * DAY)
    assert result.brier == pytest.approx((0 + 0.64 + 0.16 + 0.16 + 0.04 + 1) / 6)
    assert [b.matched for b in result.bands] == [1, 1, 1, 1, 2]
    assert [b.observed_rate for b in result.bands] == [0, 1, 0, 1, 0.5]
    assert result.bands[-1].mean_score == 0.9
    assert "reference" not in result.model_dump() and "secret" not in result.model_dump_json()


def test_summary_recovery_and_refusals() -> None:
    from ml_framework.monitoring import summarize

    cutoff = T + 4 * DAY
    early = summarize(CURRENT, LABELS, as_of=cutoff)
    assert (early.current, early.matched, early.missing, early.immature) == (4, 1, 2, 1)
    assert early.brier == 0 and early.bands[1].observed_rate is None
    for rows, labels in (
        ((), LABELS),
        (CURRENT * 2, LABELS),
        (CURRENT, LABELS * 2),
        (CURRENT, (label(8, 9, 1),)),
        (CURRENT, (label(0, 0, 0),)),
        ((point(5, 0.5),), ()),
        ((CURRENT[0].model_copy(update={"score": float("nan")}),), ()),
    ):
        with pytest.raises(ValueError):
            summarize(rows, labels, as_of=cutoff)
    late = summarize(CURRENT, LABELS, as_of=cutoff + DAY)
    assert (late.matched, late.missing, late.immature) == (3, 1, 0)
    assert late.brier == pytest.approx(0.85 / 3)
    assert early == summarize(CURRENT, LABELS, as_of=cutoff)
    assert summarize(CURRENT, (), as_of=cutoff).brier is None


def test_member_identity_stays_private() -> None:
    from ml_framework.monitoring import WindowMember

    item = WindowMember(key="private-key", scored_at=T, mature_at=T + DAY)
    assert "private-key" not in repr(item)
    with pytest.raises(ValueError) as caught:
        WindowMember.model_validate({"key": "private-key", "scored_at": T})
    assert "private-key" not in str(caught.value)


def test_legacy_window_error_before_label_join() -> None:
    with pytest.raises(ValueError, match="reference observations must precede"):
        monitor(CURRENT, CURRENT, (label(8, 9, 1),), as_of=T + 5 * DAY)


def test_distinct_keys_at_one_instant() -> None:
    from ml_framework.monitoring import summarize

    first = point(0, 0.1)
    second = point(0, 0.9).model_copy(update={"key": "other"})
    one = label(0, 1, 1)
    two = label(0, 1, 0).model_copy(update={"key": "other"})
    result = summarize((first, second), (two, one), as_of=T + 2 * DAY)
    assert result.matched == 2 and result.bands[0].observed_rate == 1
    assert result.bands[-1].observed_rate == 0
    with pytest.raises(ValueError):
        summarize((first,), (two,), as_of=T + 2 * DAY)


def verify_late_labels(
    baseline: dict[str, float],
    scores: dict[str, float],
    actuals: dict[str, int],
    cutoff: datetime,
) -> float:
    """Check one frozen score batch on both sides of two separate cutoff clocks."""
    from statistics import fmean

    from examples.drift_policy import Revision, assess

    assert scores.keys() == actuals.keys() and len(scores) == 100
    reference = tuple(
        Observation(key=k, scored_at=cutoff - 31 * DAY, mature_at=cutoff - DAY, score=p)
        for k, p in baseline.items()
    )
    mature = cutoff + 30 * DAY
    late = mature + DAY
    current = tuple(
        Observation(key=k, scored_at=cutoff, mature_at=mature, score=p) for k, p in scores.items()
    )
    labels = tuple(
        Outcome(
            key=k,
            scored_at=cutoff,
            actual=actuals[k],
            recorded_at=late if i % 2 else cutoff + DAY,
        )
        for i, k in enumerate(sorted(scores))
    )
    tick = timedelta(microseconds=1)
    early = monitor(reference, current, labels, as_of=mature - tick)
    assert (early.matched, early.missing, early.immature) == (0, 0, 100)
    assert early.brier is None and all(b.observed_rate is None for b in early.bands)
    on_time = monitor(reference, current, labels[::-1], as_of=mature)
    assert (on_time.matched, on_time.missing, on_time.immature) == (50, 50, 0)
    assert on_time.brier == pytest.approx(
        fmean((scores[k] - actuals[k]) ** 2 for k in sorted(scores)[::2])
    )
    changed = tuple(
        x.model_copy(update={"actual": 1 - x.actual}) if x.recorded_at == late else x
        for x in labels
    )
    assert on_time == monitor(reference, current, changed, as_of=mature)
    assert monitor(reference, current, labels, as_of=late - tick).matched == 50
    complete = monitor(reference, current, labels, as_of=late)
    assert (complete.matched, complete.missing, complete.immature) == (100, 0, 0)
    expected = fmean((scores[k] - actuals[k]) ** 2 for k in scores)
    assert complete.brier == pytest.approx(expected)
    assert early.total_variation == on_time.total_variation == complete.total_variation
    assert not any(k in complete.model_dump_json() for k in scores)
    assert early == monitor(reference, current[::-1], changed, as_of=mature - tick)
    # Score variation can trigger a private review immediately. The policy requires
    # every mature label before disclosing the outcome loss for this window.
    revisions = tuple(Revision.model_validate(x.model_dump()) for x in labels)
    waiting = assess(reference, current, revisions, as_of=mature - tick)
    gap = assess(reference, current, revisions, as_of=late - tick)
    ready = assess(reference, current, revisions[::-1], as_of=late)
    assert waiting.immature == 100 and not waiting.gap_review and waiting.brier is None
    assert gap.missing == 50 and gap.gap_review and gap.brier is None
    assert (
        ready.first_late == 50 and not ready.gap_review and ready.brier == pytest.approx(expected)
    )
    for report in (waiting, gap, ready):
        assert report.drift == "review" and not report.authorized
        assert report.variation == pytest.approx(complete.total_variation)
    return expected
