"""Offline score drift and binary outcome diagnostics. No release authority."""

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from math import fsum
from statistics import fmean
from typing import Annotated, Self

from ml_contracts.base import (
    Contract,
    ContractBase,
    Digest,
    NonEmpty,
    PositiveInt,
    Task,
    canonical_digest,
)
from ml_contracts.workflow import Monitor
from pydantic import ConfigDict, Field, model_validator, validate_call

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


class WindowPoint(ContractBase):
    """A keyed, already-scored observation with optional mature outcome evidence."""

    key: NonEmpty
    unit: NonEmpty
    at: Time
    feature: float
    prediction: float
    mature: Time
    actual: float | None = None
    available: Time | None = None
    lead: PositiveInt | None = None


class Signals(ContractBase):
    """Aggregate, revision-specific drift and outcome evidence under a frozen policy."""

    plan: Monitor
    task: Task
    population: NonEmpty
    model_digest: Digest
    config_id: Digest
    source_digest: Digest
    reference: Digest
    observations: Digest
    rows: PositiveInt
    units: PositiveInt
    input_shift: Annotated[float, Field(ge=0, le=1)]
    score_shift: Annotated[float, Field(ge=0, le=1)]
    immature: Annotated[int, Field(ge=0)]
    missing: Annotated[int, Field(ge=0)]
    loss: Annotated[float, Field(ge=0)] | None
    lead_errors: tuple[tuple[int, float], ...] = ()

    @model_validator(mode="after")
    def support(self) -> Self:
        """Do not accept an outcome statistic unless complete support was recorded."""
        if (
            self.units > self.rows
            or self.immature + self.missing > self.rows
            or (self.loss is not None) != (self.eligible() and self.task != "clustering")
            or bool(self.lead_errors) != (self.task == "forecasting" and self.loss is not None)
        ):
            raise ValueError("inconsistent monitoring support")
        return self

    def stream(self) -> str:
        """Bind the reference, population and fixed policy separately from dated windows."""
        fixed = self.plan.model_dump(
            mode="json", exclude={"score_run", "observe_start", "observe_end", "as_of"}
        )
        return canonical_digest(
            {
                "reference": self.reference,
                "task": self.task,
                "population": self.population,
                "model": self.model_digest,
                "policy": fixed,
                "slice": "all",
            }
        )

    def eligible(self) -> bool:
        """Withhold small windows and unsupported recoveries."""
        return self.units >= self.plan.min_units and not (self.immature or self.missing)


def _variation(before: list[float], after: list[float], edges: tuple[float, ...] | None) -> float:
    """Compute total variation with right-open numeric bins or aligned cluster identities."""
    left = Counter(bisect_right(edges, v) if edges else v for v in before)
    right = Counter(bisect_right(edges, v) if edges else v for v in after)
    return (
        fsum(abs(left[i] / len(before) - right[i] / len(after)) for i in left.keys() | right.keys())
        / 2
    )


def compare_windows(
    reference: tuple[WindowPoint, ...],
    current: tuple[WindowPoint, ...],
    plan: Monitor,
    *,
    task: Task,
    model_digest: str,
    population: str,
    config_id: str | None = None,
    source_digest: str | None = None,
) -> Signals:
    """Compare complete historical and current rosters without training or claim effects.

    Forecast keys include origin and lead. Cluster IDs must already be aligned to
    the frozen reference model. An incomplete label roster never produces a loss.
    """
    plan = Monitor.model_validate(plan)
    if task == "classification" and any(not 0 < value < 1 for value in plan.score_edges):
        raise ValueError("require probability boundaries")
    if not plan.input_edges or not plan.score_edges:
        raise ValueError("require frozen bins")
    for rows, start, end in (
        (reference, plan.reference_start, plan.reference_end),
        (current, plan.observe_start, plan.observe_end),
    ):
        if not rows or len({r.key for r in rows}) != len(rows):
            raise ValueError("empty or duplicate window keys")
        for r in rows:
            WindowPoint.model_validate(r)
            if (
                not start <= r.at < end
                or r.mature < r.at
                or (r.mature == r.at and task != "clustering")
                or (r.available and r.available <= r.at)
            ):
                raise ValueError("invalid window timing")
            if task == "classification" and (
                not 0 <= r.prediction <= 1 or r.actual not in (None, 0, 1)
            ):
                raise ValueError("invalid binary observation")
            if task == "clustering" and (not r.prediction.is_integer() or r.actual is not None):
                raise ValueError("require aligned clusters without labels")
            if task == "forecasting" and r.lead is None:
                raise ValueError("missing forecast lead")
    if task == "forecasting" and {(r.unit, r.lead) for r in reference} != {
        (r.unit, r.lead) for r in current
    }:
        raise ValueError("forecast roster changed")
    if len({r.unit for r in reference}) < plan.min_units:
        raise ValueError("insufficient reference")
    units = len({r.unit for r in current})
    immature = missing = 0
    errors: dict[int, list[float]] = {}
    if task != "clustering":
        for r in current:
            if r.mature > plan.as_of:
                immature += 1
            elif r.actual is None or not r.available or r.available > plan.as_of:
                missing += 1
            else:
                delta = abs(r.prediction - r.actual)
                errors.setdefault(r.lead or 0, []).append(
                    delta**2 if task == "classification" else delta
                )
    loss = None
    leads: tuple[tuple[int, float], ...] = ()
    if errors and not immature and not missing and units >= plan.min_units:
        loss = fmean(value for group in errors.values() for value in group)
        if task == "forecasting":
            leads = tuple((h, fmean(errors[h])) for h in sorted(errors))

    def identity(rows: tuple[WindowPoint, ...]) -> str:
        """Bind complete as-of inputs independently of file ordering."""
        return canonical_digest(
            [
                (
                    r
                    if r.available and max(r.mature, r.available) <= plan.as_of
                    else r.model_copy(update={"actual": None, "available": None})
                ).digest()
                for r in sorted(rows, key=lambda x: x.key)
            ]
        )

    observed = identity(current)
    return Signals(
        plan=plan,
        task=task,
        population=population,
        model_digest=model_digest,
        config_id=config_id or plan.digest(),
        source_digest=source_digest or observed,
        reference=identity(reference),
        observations=observed,
        units=units,
        rows=len(current),
        input_shift=_variation(
            [r.feature for r in reference], [r.feature for r in current], plan.input_edges
        ),
        score_shift=_variation(
            [r.prediction for r in reference],
            [r.prediction for r in current],
            None if task == "clustering" else plan.score_edges,
        ),
        loss=loss,
        lead_errors=leads,
        immature=immature,
        missing=missing,
    )
