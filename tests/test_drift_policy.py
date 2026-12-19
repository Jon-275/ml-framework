"""Pin illustrative M21a thresholds before any shadow alert replay."""

from datetime import UTC, datetime, timedelta, timezone
from itertools import permutations

import pytest
from examples.drift_policy import Revision, assess
from ml_framework.monitoring import Observation

DAY = timedelta(days=1)
T = datetime(2026, 1, 1, tzinfo=UTC)
END = T + 30 * DAY


def point(key: str, score: float, at: datetime = T) -> Observation:
    return Observation(key=key, scored_at=at, score=score, mature_at=at + 30 * DAY)


def revise(key: str, day: int, actual: int | None, at: datetime = T) -> Revision:
    return Revision(key=key, scored_at=at, recorded_at=at + day * DAY, actual=actual)


REF = tuple(point(str(i), 0.1, T - 31 * DAY) for i in range(100))


@pytest.mark.parametrize("moved,expected", [(9, "below"), (10, "review"), (11, "review")])
def test_threshold_and_support(moved: int, expected: str) -> None:
    scores = tuple(point(str(i), 0.2 if i < moved else 0.1) for i in range(100))
    labels = tuple(revise(str(i), 30, 0) for i in range(100))
    before = assess(REF, scores, labels, as_of=END - timedelta(microseconds=1))
    assert before.immature == 100 and not before.gap_review
    assert before.drift == expected and before.brier is None
    report = assess(REF, scores, labels, as_of=END)
    assert report.drift == expected
    assert report.variation == moved / 100
    assert report.true_negatives == 100 and not report.gap_review
    assert report.brier == pytest.approx((moved * 0.04 + (100 - moved) * 0.01) / 100)
    assert not report.authorized
    assert assess(REF[:-1], scores, labels, as_of=END).drift == "insufficient"
    small = assess(REF, scores[:-1], labels[:-1], as_of=END)
    assert small.drift == "insufficient" and small.brier is None
    gap = assess(REF, scores, labels[:-1], as_of=END)
    assert gap.drift == expected and gap.gap_review and gap.brier is None


def test_visible_history_and_repeated_key() -> None:
    rows = (point("PRIVATE", 0.49), point("PRIVATE", 0.5, T + DAY), point("else", 0.6))
    initial = revise("PRIVATE", 31, 0)
    history = (initial, revise("PRIVATE", 32, 1), revise("PRIVATE", 33, None))
    early = revise("PRIVATE", 3, 0, T + DAY)
    assert assess(REF, rows, (early,), as_of=END - DAY).immature == 3
    before = assess(REF, rows, (early,), as_of=END)
    assert (before.immature, before.missing, before.unknown) == (1, 2, 0)
    for order in permutations(history):
        facts = (*order, early)
        assert assess(REF, rows, facts, as_of=END) == before
        for day, expected in [(31, (2, 0, 1, 0)), (32, (1, 1, 0, 0)), (33, (1, 0, 0, 1))]:
            r = assess(REF, rows[::-1], facts, as_of=T + day * DAY)
            assert (r.zeros, r.ones, r.true_negatives, r.unknown) == expected
            assert r.missing == 1 and r.immature == 0 and r.first_late == 1
            assert r.corrected == int(day > 31)
            assert r.gap_review and r.brier is None and "PRIVATE" not in repr(r)
            assert r.zeros + r.ones + r.missing + r.unknown + r.immature == len(rows)
    restored = assess(REF, rows, (*history, early, revise("PRIVATE", 34, 0)), as_of=T + 34 * DAY)
    assert restored.true_negatives == 1 and restored.unknown == 0


def test_reject_ambiguous_histories() -> None:
    row = point("PRIVATE", 0.2)
    fact = revise("PRIVATE", 30, 1)
    same = END.astimezone(timezone(timedelta(hours=-8)))
    for facts in (
        (fact, fact),
        (fact, fact.model_copy(update={"recorded_at": same, "actual": 0})),
        (revise("PRIVATE", 0, 1),),
        (revise("OTHER", 31, 1),),
        (fact.model_copy(update={"actual": True}),),
    ):
        with pytest.raises(ValueError, match="invalid monitoring inputs") as exc:
            assess(REF, (row,), facts, as_of=END)
        assert "PRIVATE" not in str(exc.value)
    for current in ((row, row), (row.model_copy(update={"mature_at": END + DAY}),), REF):
        with pytest.raises(ValueError, match="invalid monitoring inputs"):
            assess(REF, current, (), as_of=END)


def test_unequal_windows_and_visible_withdrawal() -> None:
    scores = tuple(point(str(i), 1.0 if i < 20 else 0.0) for i in range(200))
    withheld = tuple(revise(str(i), 30, None) for i in range(200))
    review = assess(REF, scores, withheld, as_of=END)
    assert (review.variation, review.drift) == (0.1, "review")
    assert (review.unknown, review.missing, review.immature) == (200, 0, 0)
    assert review.gap_review and review.true_negatives == 0 and review.brier is None
    changed = assess(REF, scores, (*withheld, revise("0", 31, 0)), as_of=END + DAY)
    assert (changed.corrected, changed.first_late, changed.unknown, changed.zeros) == (1, 0, 199, 1)
    assert changed.true_negatives == 0
