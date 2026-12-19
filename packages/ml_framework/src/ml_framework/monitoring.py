"""Offline score drift and binary outcome diagnostics. No release authority."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from math import fsum
from statistics import fmean
from typing import Annotated

from ml_contracts.base import Contract, NonEmpty
from pydantic import ConfigDict, Field, validate_call

from .history import Time


class _Identity(Contract):
    """A prediction and its outcome share the full key and scoring instant."""

    key: NonEmpty
    scored_at: Time

    def identity(self) -> tuple[str, datetime]:
        """Match instants across UTC offsets."""
        return self.key, self.scored_at.astimezone(UTC)


class Observation(_Identity):
    """A binary score with a predeclared outcome window end."""

    score: Annotated[float, Field(ge=0, le=1)]
    mature_at: Time


class Outcome(_Identity):
    """An observed binary label and the instant it became available."""

    actual: Annotated[int, Field(ge=0, le=1)]
    recorded_at: Time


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

    as_of: Time
    reference: int
    current: int
    matched: int
    missing: int
    immature: int
    total_variation: float
    brier: float | None
    bands: tuple[Band, ...]


class WindowMember(_Identity):
    """One planned score time and its outcome window end, before prediction."""

    model_config = ConfigDict(hide_input_in_errors=True)
    key: NonEmpty = Field(repr=False)
    mature_at: Time


class WindowBand(Contract):
    """Outcomes in one probability range in a single scoring window."""

    lower: float
    upper: float
    current: int
    matched: int
    mean_score: float | None
    observed_rate: float | None


class WindowSummary(Contract):
    """Aggregate one scoring window without requiring a reference distribution."""

    as_of: Time
    current: int
    matched: int
    missing: int
    immature: int
    brier: float | None
    bands: tuple[WindowBand, ...]


@dataclass(frozen=True)
class _Alignment:
    """One eligible label or a missing value per row, in roster order."""

    actual: tuple[int | None, ...] = field(repr=False)
    missing: int
    immature: int


def _check(rows: tuple[Observation | WindowMember, ...], cutoff: datetime) -> None:
    """Require a nonempty past roster with unambiguous identities and windows."""
    if not rows or len({row.identity() for row in rows}) != len(rows):
        raise ValueError("supply a nonempty window of unique observations")
    for row in rows:
        time = row.identity()[1]
        if time > cutoff or row.mature_at.astimezone(UTC) <= time:
            raise ValueError("score is in the future or outcome window is invalid")


def _align(
    current: tuple[Observation | WindowMember, ...], outcomes: tuple[Outcome, ...], cutoff: datetime
) -> _Alignment:
    """Join checked rows by full identity. Maturity takes priority over availability."""
    labels = {label.identity(): label for label in outcomes}
    if len(labels) != len(outcomes) or labels.keys() - {row.identity() for row in current}:
        raise ValueError("require at most one outcome per current observation")
    actual: list[int | None] = []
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
            actual.append(label.actual)
            continue
        actual.append(None)
    return _Alignment(tuple(actual), missing, immature)


def _band(score: float) -> int:
    """The last of five equal ranges includes one."""
    return min(4, int(score * 5))


@validate_call(config=ConfigDict(strict=True, hide_input_in_errors=True))
def summarize(
    current: tuple[Observation, ...], outcomes: tuple[Outcome, ...], *, as_of: Time
) -> WindowSummary:
    """Report matched-row Brier loss and event rates for one window.

    Reject duplicate identities, orphan outcomes and invalid scoring windows.
    Keep immature and missing counts separate. Empty estimates are null.
    """
    _check(current, as_of)
    return _summarize(current, outcomes, as_of)


def _summarize(
    current: tuple[Observation, ...], outcomes: tuple[Outcome, ...], as_of: datetime
) -> WindowSummary:
    """Aggregate after validating the roster and any reference window."""
    aligned = _align(current, outcomes, as_of)
    after = [0] * 5
    matched: list[list[tuple[float, int]]] = [[] for _ in after]
    for row, value in zip(current, aligned.actual, strict=True):
        index = _band(row.score)
        after[index] += 1
        if value is not None:
            matched[index].append((row.score, value))
    count = len(current) - aligned.missing - aligned.immature
    return WindowSummary(
        as_of=as_of,
        current=len(current),
        matched=count,
        missing=aligned.missing,
        immature=aligned.immature,
        brier=fmean((x - y) ** 2 for pairs in matched for x, y in pairs) if count else None,
        bands=tuple(
            WindowBand(
                lower=i / 5,
                upper=(i + 1) / 5,
                current=after[i],
                matched=len(pairs),
                mean_score=fmean(x for x, _ in pairs) if pairs else None,
                observed_rate=fmean(y for _, y in pairs) if pairs else None,
            )
            for i, pairs in enumerate(matched)
        ),
    )


@validate_call(config=ConfigDict(strict=True, hide_input_in_errors=True))
def monitor(
    reference: tuple[Observation, ...],
    current: tuple[Observation, ...],
    outcomes: tuple[Outcome, ...],
    *,
    as_of: Time,
) -> Diagnostics:
    """Compare disjoint windows for one classifier using labels known by the cutoff."""
    cutoff = as_of.astimezone(UTC)
    _check(reference, cutoff)
    _check(current, cutoff)
    if max(row.identity()[1] for row in reference) >= min(row.identity()[1] for row in current):
        raise ValueError("reference observations must precede current observations")
    summary = _summarize(current, outcomes, cutoff)
    before = [0] * 5
    for row in reference:
        before[_band(row.score)] += 1
    bands = tuple(
        Band(reference=before[i], **band.model_dump(exclude={"schema_version"}))
        for i, band in enumerate(summary.bands)
    )
    return Diagnostics(
        as_of=cutoff,
        reference=len(reference),
        current=len(current),
        matched=summary.matched,
        missing=summary.missing,
        immature=summary.immature,
        total_variation=fsum(
            abs(b.reference / len(reference) - b.current / len(current)) for b in bands
        )
        / 2,
        brier=summary.brier,
        bands=bands,
    )
