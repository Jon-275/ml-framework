"""Illustrative 30-day binary monitoring policy. Private aggregate review only."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import timedelta
from typing import Annotated, Literal

from ml_contracts.base import Contract, NonEmpty
from ml_framework.history import Time
from ml_framework.monitoring import Observation, Outcome, monitor
from pydantic import ConfigDict, Field, validate_call


class Revision(Contract):
    """One label as recorded. A null value explicitly withdraws an earlier answer."""

    model_config = ConfigDict(hide_input_in_errors=True)
    key: NonEmpty = Field(repr=False)
    scored_at: Time
    recorded_at: Time
    actual: Annotated[int, Field(ge=0, le=1)] | None = Field(repr=False)


@dataclass(frozen=True)
class Review:
    """A private review at one cutoff with overlapping revision diagnostics."""

    as_of: Time
    reference: int
    current: int
    variation: float
    drift: Literal["insufficient", "below", "review"]
    immature: int
    missing: int
    unknown: int
    zeros: int
    ones: int
    true_negatives: int
    first_late: int
    corrected: int
    brier: float | None
    gap_review: bool
    authorized: Literal[False] = False
    policy: Literal["binary-30d-v1"] = "binary-30d-v1"


def assess(
    reference: tuple[Observation, ...],
    current: tuple[Observation, ...],
    revisions: tuple[Revision, ...],
    *,
    as_of: Time,
) -> Review:
    """Apply the frozen example policy without changing the supplied history or sending alerts."""
    try:
        return _review(reference, current, revisions, as_of)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("invalid monitoring inputs") from None


@validate_call(config=ConfigDict(strict=True, hide_input_in_errors=True))
def _review(
    reference: tuple[Observation, ...],
    current: tuple[Observation, ...],
    revisions: tuple[Revision, ...],
    cutoff: Time,
) -> Review:
    """Resolve the latest visible revision and leave original engine validation intact."""
    for row in (*reference, *current):
        if row.mature_at - row.scored_at != timedelta(days=30):
            raise ValueError("horizon differs")
    roster = {r.identity() for r in current}
    seen = set()
    visible: dict[tuple[str, Time], list[Revision]] = defaultdict(list)
    for rev in revisions:
        key = rev.key, rev.scored_at
        stamp = key, rev.recorded_at
        if key not in roster or stamp in seen or rev.recorded_at <= rev.scored_at:
            raise ValueError("ambiguous revision")
        seen.add(stamp)
        if rev.recorded_at <= cutoff:
            visible[key].append(rev)

    labels = []
    late = corrected = unknown = zeros = negatives = 0
    for row in current:
        history = visible[row.identity()]
        if row.mature_at > cutoff or not history:
            continue
        history.sort(key=lambda r: r.recorded_at)
        late += history[0].recorded_at > row.mature_at
        corrected += len(history) > 1
        last = history[-1]
        if last.actual is None:
            unknown += 1
            continue
        zeros += last.actual == 0
        negatives += last.actual == 0 and row.score < 0.5
        labels.append(
            Outcome(
                key=row.key,
                scored_at=row.scored_at,
                actual=last.actual,
                recorded_at=last.recorded_at,
            )
        )

    result = monitor(reference, current, tuple(labels), as_of=cutoff)
    # Compare the exact band shares before rounding the value for display.
    n, m = result.reference, result.current
    distance = sum(abs(b.reference * m - b.current * n) for b in result.bands)
    drift: Literal["insufficient", "review", "below"] = "insufficient"
    if min(n, m) >= 100:
        drift = "review" if 5 * distance >= n * m else "below"
    return Review(
        as_of=cutoff,
        reference=n,
        current=m,
        variation=distance / (2 * n * m),
        drift=drift,
        immature=result.immature,
        missing=result.missing - unknown,
        unknown=unknown,
        zeros=zeros,
        ones=result.matched - zeros,
        true_negatives=negatives,
        first_late=late,
        corrected=corrected,
        brier=result.brier if result.matched == m and m >= 100 else None,
        gap_review=result.missing > 0,
    )
