"""Immutable evidence for workflow/1. Publication and authority live outside this record."""

from __future__ import annotations

import json
import math
from typing import Annotated, ClassVar, Literal, Self

from pydantic import Field, model_validator

from .base import ContractBase, Digest, NonEmpty, SafeValueError, Task, distinct
from .workflow import Fraction, Name

type Count = Annotated[int, Field(ge=0)]
type Verdict = Literal["eligible_for_review", "retain_baseline", "blocked", "unavailable"]
type Direction = Literal["maximize", "minimize", "target", "descriptive"]


class Decision(ContractBase):
    """Recommendation for review. A decision cannot activate a model."""

    question: NonEmpty
    verdict: Verdict
    summary: NonEmpty
    owner: NonEmpty
    action: NonEmpty
    blockers: tuple[NonEmpty, ...]
    limitations: NonEmpty
    criteria: NonEmpty

    @model_validator(mode="after")
    def reasons(self) -> Self:
        """A blocked recommendation names every unmet condition."""
        if bool(self.blockers) != (self.verdict == "blocked"):
            raise SafeValueError("check verdict and blockers")
        return self


class Dispositions(ContractBase):
    """Disjoint row counts. Delivery is a separate coverage measure."""

    design: NonEmpty
    source: Count
    rejected: Count
    excluded: Count
    train: Count
    calibration: Count = Field(default=0, exclude_if=lambda x: x == 0)
    validation: Count
    audit: Count
    purged: Count
    score: Count
    delivered: Count

    @model_validator(mode="after")
    def reconcile(self) -> Self:
        """Require complete coverage of the original source."""
        if self.source != (
            self.rejected
            + self.excluded
            + self.train
            + self.calibration
            + self.validation
            + self.audit
            + self.purged
            + self.score
        ):
            raise SafeValueError("source counts do not reconcile")
        return self


class Support(ContractBase):
    """Counts on one measurement scope. Unknown counts stay null."""

    rows: Count | None
    units: Count | None
    events: Count | None
    series: Count | None
    groups: Count | None

    @model_validator(mode="after")
    def reconcile(self) -> Self:
        """All contributing units must have observations."""
        if self.rows is not None and any(
            n is not None and n > self.rows
            for n in (self.units, self.events, self.series, self.groups)
        ):
            raise SafeValueError("support exceeds observations")
        return self


class Uncertainty(ContractBase):
    """An interval or a named absence with complete resampling counts."""

    method: NonEmpty
    level: Fraction | None
    lower: float | None
    upper: float | None
    seed: Annotated[str, Field(pattern="^(0|[1-9][0-9]{0,19})$")] | None
    resample: NonEmpty
    attempted: Count | None
    usable: Count | None
    omitted: Count | None

    @model_validator(mode="after")
    def reconcile(self) -> Self:
        """Retain omissions and forbid an interval without a usable draw."""
        if self.attempted is None:
            if self.usable is not None or self.omitted is not None:
                raise SafeValueError("missing attempted draws")
        elif (
            self.usable is None
            or self.omitted is None
            or (self.attempted != self.usable + self.omitted)
        ):
            raise SafeValueError("draw counts do not reconcile")
        if self.attempted and self.seed is None:
            raise SafeValueError("missing draw seed")
        if self.lower is not None or self.upper is not None:
            if (
                not self.usable
                or self.level is None
                or self.lower is None
                or (self.upper is not None and self.lower > self.upper)
            ):
                raise SafeValueError("check interval and usable draws")
        return self


type Measure = Literal[
    "roc_auc",
    "average_precision",
    "brier",
    "log_loss",
    "mae",
    "rmse",
    "bias",
    "mase",
    "silhouette",
    "adjusted_rand",
    "stability",
    "total_variation",
]
type Reason = Literal[
    "Paired result",
    "Descriptive only",
    "Descriptive only, two seeds",
    "Descriptive only, correlated series",
    "Only one class",
    "Labels immature",
    "Missing labels",
    "Missing reference",
    "Zero scale",
    "Insufficient support",
    "Privacy",
    "Not requested",
    "Not applicable",
]


def direction_for(metric: Measure) -> Direction:
    """Identify the objective independently of which model won."""
    if metric in ("roc_auc", "average_precision", "silhouette", "adjusted_rand", "stability"):
        return "maximize"
    return "target" if metric == "bias" else "minimize"


class MetricRecord(ContractBase):
    """One unrounded metric, with the source, panel scope and denominator."""

    id: Measure
    scope: NonEmpty
    source: NonEmpty
    status: Literal["available", "missing", "undefined", "suppressed", "inapplicable"]
    reason: Reason
    unit: NonEmpty
    direction: Direction
    candidate: float | None
    baseline: float | None
    gain: float | None
    minimum_gain: Annotated[float, Field(ge=0)] | None
    support: Support
    uncertainty: Uncertainty

    @model_validator(mode="after")
    def validate_values(self) -> Self:
        """Reject incorrect directions, invented zeroes and impossible scores."""
        if self.direction != direction_for(self.id):
            raise SafeValueError("metric direction mismatch")
        measured = self.status == "available"
        if measured != (self.reason == "Paired result" or self.reason.startswith("Descriptive")):
            raise SafeValueError("status and reason disagree")
        if not measured:
            if any(
                v is not None
                for v in (self.candidate, self.baseline, self.gain, self.uncertainty.lower)
            ):
                raise SafeValueError("withheld score must be absent")
            return self
        if self.candidate is None or (self.reason == "Paired result" and self.baseline is None):
            raise SafeValueError("missing measured value")
        for value in (self.candidate, self.baseline):
            if value is None or self.id == "bias":
                continue
            low = -1 if self.id in ("silhouette", "adjusted_rand") else 0
            bounded = self.id not in ("mae", "rmse", "mase", "log_loss")
            if value < low or (bounded and value > 1):
                raise SafeValueError("metric outside domain")
        if self.baseline is None or self.direction == "target":
            if self.gain is not None:
                raise SafeValueError("gain needs a directed comparison")
        else:
            gain = (self.candidate - self.baseline) * (1 if self.direction == "maximize" else -1)
            if self.gain is None or not math.isclose(self.gain, gain, abs_tol=1e-14):
                raise SafeValueError("inconsistent gain")
        return self


class Module(ContractBase):
    """A reference to approved evidence or the reason for its absence."""

    status: Literal["available", "missing", "blocked", "inapplicable", "suppressed"]
    detail: NonEmpty


class Modules(ContractBase):
    """Exactly one result per stage, including stages outside the requested mode."""

    C01: Module
    C02: Module
    C03: Module
    C04: Module
    C05: Module
    C06: Module
    C07: Module
    C08: Module
    C09: Module
    C10: Module
    C11: Module
    C12: Module


class Reproduction(ContractBase):
    """Approved references for replay. Supplied predictions may have no fitted model."""

    config: Digest
    input: Digest
    model: NonEmpty
    runtime: NonEmpty
    inventory: tuple[NonEmpty, ...]
    usage: NonEmpty


class AnalysisRecord(ContractBase):
    """Committed analysis, independent of any presentation and its publication status."""

    CURRENT_SCHEMA_VERSION: ClassVar[str] = "v1"
    schema_version: Literal["analysis.v1"]
    analysis_id: Name
    run_id: Name
    task: Task
    mode: Literal["fit_and_evaluate", "compare", "score", "monitor"]
    run_status: Literal["committed"]
    decision: Decision
    data: Dispositions
    metrics: tuple[MetricRecord, ...]
    diagnostics: tuple[NonEmpty, ...]
    modules: Modules
    reproduction: Reproduction

    @model_validator(mode="after")
    def complete(self) -> Self:
        """Refuse ambiguous scopes and recommendations without measurements."""
        distinct(self.reproduction.inventory, "inventory")
        if len({(m.id, m.scope) for m in self.metrics}) != len(self.metrics):
            raise SafeValueError("duplicate metric scope")
        allowed = {
            "classification": {"roc_auc", "average_precision", "brier", "log_loss"},
            "regression": {"mae", "rmse", "bias"},
            "clustering": {"silhouette", "stability", "adjusted_rand"},
            "forecasting": {"mase", "mae", "bias"},
        }[self.task]
        if self.mode == "monitor":
            allowed = {"total_variation"}
        if self.mode == "score" and self.metrics:
            raise SafeValueError("a score batch cannot establish outcome performance")
        available = self.data.score if self.mode == "monitor" else self.data.validation
        for metric in self.metrics:
            support = metric.support
            if metric.id not in allowed:
                raise SafeValueError("metric does not match task")
            if any(
                n is not None and n > available
                for n in (
                    support.rows,
                    support.units,
                    support.events,
                    support.series,
                    support.groups,
                )
            ):
                raise SafeValueError("metric support exceeds the evaluation panel")
            if metric.status == "available" and not support.rows:
                raise SafeValueError("missing observed support")
        if self.decision.verdict in ("eligible_for_review", "retain_baseline"):
            self._recommendation()
        return self

    def _recommendation(self) -> None:
        """Reconcile the verdict with the primary comparison on unrounded values."""
        if (
            self.mode in ("score", "monitor")
            or not self.metrics
            or self.modules.C06.status != "available"
            or self.modules.C07.status != "available"
        ):
            raise SafeValueError("decision lacks an evaluated comparison")
        primary = self.metrics[0]
        support = primary.support
        if (
            primary.reason != "Paired result"
            or primary.gain is None
            or primary.minimum_gain is None
            or support.rows != self.data.validation
            or support.units is None
            or support.units < 2
            or primary.id
            not in {
                "classification": ("roc_auc", "brier"),
                "regression": ("mae",),
                "forecasting": ("mase",),
                "clustering": ("silhouette",),
            }[self.task]
        ):
            raise SafeValueError("decision lacks a supported primary comparison")
        if self.task == "classification" and (
            not support.events
            or support.events > support.units
            or support.events * 2 > self.data.validation
        ):
            raise SafeValueError("missing or inconsistent minority class support")
        if self.task == "forecasting" and support.series != support.units:
            raise SafeValueError("forecast comparison requires independent series support")
        if self.task == "clustering":
            self._stability()
            evidence = primary.gain
        else:
            interval = primary.uncertainty
            if (
                interval.lower is None
                or interval.upper is not None
                or interval.omitted != 0
                or interval.usable != interval.attempted
                or (self.mode == "fit_and_evaluate" and interval.lower > primary.gain)
            ):
                raise SafeValueError("decision requires a complete one-sided bound")
            # Supplied comparisons may use an uncapped order statistic.
            evidence = min(primary.gain, interval.lower)
        passes = evidence > 0 and evidence >= primary.minimum_gain
        if passes != (self.decision.verdict == "eligible_for_review"):
            raise SafeValueError("decision contradicts the measured gain rule")

    def _stability(self) -> None:
        """A descriptive cluster recommendation requires the anchor stability gate."""
        checks = [m for m in self.metrics if m.id == "stability"]
        if len(checks) != 1:
            raise SafeValueError("missing cluster stability")
        check = checks[0]
        if (
            check.candidate is None
            or check.minimum_gain is None
            or check.candidate < check.minimum_gain
            or check.support != self.metrics[0].support
            or self.metrics[0].uncertainty.lower is not None
        ):
            raise SafeValueError("cluster stability does not support a recommendation")

    def canonical(self) -> bytes:
        """Recheck the frozen evidence and seal it with one deterministic encoding."""
        checked = type(self).model_validate(self)
        return json.dumps(
            checked.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
            ensure_ascii=False,
        ).encode()


class Measures(ContractBase):
    """Private comparison inputs preserved until a policy has consumed the evidence."""

    panel_digest: Digest
    rule_digest: Digest
    candidate_digest: Digest
    reference_digest: Digest
    config_id: Digest
    metrics: Annotated[tuple[MetricRecord, ...], Field(min_length=1)]
    train: Count
    validation: Count
    audit: Count
    purged: Count
