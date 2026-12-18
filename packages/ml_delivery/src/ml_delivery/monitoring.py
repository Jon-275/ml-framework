"""Offline score drift and binary outcome diagnostics. No release authority."""

from datetime import UTC, datetime
from math import fsum
from statistics import fmean
from typing import Annotated

from ml_contracts.base import Contract, NonEmpty
from pydantic import AwareDatetime, ConfigDict, Field, validate_call


class _Identity(Contract):
    """A prediction and its outcome share the full key and scoring instant."""

    key: NonEmpty
    scored_at: AwareDatetime

    def identity(self) -> tuple[str, datetime]:
        """Match instants across UTC offsets."""
        return self.key, self.scored_at.astimezone(UTC)


class Observation(_Identity):
    """A binary score with a predeclared outcome window end."""

    score: Annotated[float, Field(ge=0, le=1)]
    mature_at: AwareDatetime


class Outcome(_Identity):
    """An observed binary label and the instant it became available."""

    actual: Annotated[int, Field(ge=0, le=1)]
    recorded_at: AwareDatetime


class Band(Contract):
    """Counts cover both windows. Rates use only matched current observations."""

    lower: float
    upper: float
    reference: int
    current: int
    matched: int
    mean_score: float | None
    observed_rate: float | None


class Diagnostics(Contract):
    """Aggregate historical evidence with no individual identifiers."""

    as_of: AwareDatetime
    reference: int
    current: int
    matched: int
    missing: int
    immature: int
    total_variation: float
    brier: float | None
    bands: tuple[Band, ...]


def _counts(rows: tuple[Observation, ...], cutoff: datetime) -> list[int]:
    """Require a nonempty historical cohort with unambiguous identities."""
    if not rows or len({row.identity() for row in rows}) != len(rows):
        raise ValueError("supply a nonempty window of unique observations")
    counts = [0] * 5
    for row in rows:
        time = row.identity()[1]
        if time > cutoff or row.mature_at.astimezone(UTC) <= time:
            raise ValueError("score is in the future or outcome window is invalid")
        counts[min(4, int(row.score * 5))] += 1
    return counts


@validate_call(config=ConfigDict(strict=True, hide_input_in_errors=True))
def monitor(
    reference: tuple[Observation, ...],
    current: tuple[Observation, ...],
    outcomes: tuple[Outcome, ...],
    *,
    as_of: AwareDatetime,
) -> Diagnostics:
    """Compare disjoint windows for one classifier using labels known by the cutoff."""
    cutoff = as_of.astimezone(UTC)
    before, after = _counts(reference, cutoff), _counts(current, cutoff)
    if max(row.identity()[1] for row in reference) >= min(row.identity()[1] for row in current):
        raise ValueError("reference observations must precede current observations")
    labels = {label.identity(): label for label in outcomes}
    if len(labels) != len(outcomes) or labels.keys() - {row.identity() for row in current}:
        raise ValueError("require at most one outcome per current observation")
    matched: list[list[tuple[float, int]]] = [[] for _ in before]
    missing = immature = 0
    for row in current:
        label = labels.get(row.identity())
        if label and label.recorded_at.astimezone(UTC) <= row.identity()[1]:
            raise ValueError("outcome must follow scoring")
        if row.mature_at.astimezone(UTC) > cutoff:
            immature += 1
        elif label is None or label.recorded_at.astimezone(UTC) > cutoff:
            missing += 1
        else:
            matched[min(4, int(row.score * 5))].append((row.score, label.actual))
    bands = tuple(
        Band(
            lower=i / 5,
            upper=(i + 1) / 5,
            reference=before[i],
            current=after[i],
            matched=len(pairs),
            mean_score=fmean(x for x, _ in pairs) if pairs else None,
            observed_rate=fmean(y for _, y in pairs) if pairs else None,
        )
        for i, pairs in enumerate(matched)
    )
    count = len(current) - missing - immature
    return Diagnostics(
        as_of=cutoff,
        reference=len(reference),
        current=len(current),
        matched=count,
        missing=missing,
        immature=immature,
        total_variation=fsum(
            abs(b.reference / len(reference) - b.current / len(current)) for b in bands
        )
        / 2,
        brier=fmean((x - y) ** 2 for pairs in matched for x, y in pairs) if count else None,
        bands=bands,
    )
