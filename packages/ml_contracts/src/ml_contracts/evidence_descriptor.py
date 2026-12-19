"""Versioned review metadata derived from evidence. No approval or stored receipt."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from .base import Contract, Digest, Identifier, PositiveInt, SafeValueError
from .promotion import METRIC_DIRECTION, Metric


class EvidenceDescriptor(Contract):
    """Describe one observed gain. Missing counts mean unrecorded, never zero."""

    kind: Literal["evidence-descriptor"] = "evidence-descriptor"
    method: Literal["assessment", "promotion"]
    result: Digest
    plan: Digest
    candidate: Digest
    baseline: Digest
    panel: Digest
    metric: Metric
    unit: Identifier | None
    sampling: Literal["entity", "row", "series", "unknown"]
    rows: PositiveInt
    units: PositiveInt
    events: PositiveInt | None = None
    lead_us: tuple[PositiveInt, PositiveInt] | None
    alpha: Annotated[float, Field(gt=0, lt=0.5)]
    attempted: PositiveInt
    usable: PositiveInt | None
    zero_scale_series: Annotated[int, Field(ge=0)] | None = None
    design: Digest | None = None
    matched_basis: Digest | None = None

    @model_validator(mode="after")
    def consistent(self) -> Self:
        """Refuse contradictory denominators and methods even on readback."""
        if self.units > self.rows or (self.usable is not None and self.usable > self.attempted):
            raise SafeValueError("invalid evidence counts")
        if self.lead_us and self.lead_us[0] > self.lead_us[1]:
            raise SafeValueError("invalid horizon range")
        if self.method == "assessment":
            if (
                self.metric not in ("mae", "brier")
                or not self.unit
                or self.sampling != "entity"
                or not self.design
                or not self.lead_us
                or self.alpha != 0.05
                or self.events is not None
                or self.zero_scale_series is not None
                or self.usable not in (None, self.attempted)
                or (self.metric == "brier" and self.unit != "probability")
            ):
                raise SafeValueError("invalid paired assessment")
        else:
            forecast = self.metric == "mase"
            if (
                self.units < 2
                or not self.events
                or (self.metric not in ("mae", "mase") and 2 * self.events > self.rows)
                or self.matched_basis
                or self.design
                or (self.sampling == "series") != forecast
                or (self.zero_scale_series is not None) != forecast
                or (self.sampling == "row" and self.units != self.rows)
                or (forecast and self.events != self.rows)
                or (self.metric == "mae" and self.events != self.units)
                or (not forecast and self.events > self.units)
            ):
                raise SafeValueError("invalid promotion support")
        return self

    @property
    def excluded_draws(self) -> int | None:
        """Count undefined draws when the recorded evidence supports it."""
        return None if self.usable is None else self.attempted - self.usable

    @property
    def weight(self) -> str:
        """Distinguish score aggregation from the units sampled for uncertainty."""
        if self.method == "assessment":
            return "entity"
        if self.metric == "mase":
            return "series"
        return "panel" if METRIC_DIRECTION[self.metric] == "maximize" else "row"

    @property
    def direction(self) -> str:
        """Orient a positive gain toward the candidate."""
        return (
            "candidate minus reference"
            if METRIC_DIRECTION[self.metric] == "maximize"
            else "reference minus candidate"
        )

    @property
    def score_unit(self) -> str:
        """Give the score scale, distinct from the input measurement."""
        return {
            "brier": "squared probability",
            "log_loss": "nats",
            "mase": "scaled absolute error",
            "mae": self.unit or "not recorded",
        }.get(self.metric, "unitless")

    @property
    def interval(self) -> str:
        """Name the historical paired bootstrap convention."""
        return (
            "lower order statistic, uncapped"
            if self.method == "assessment"
            else "linear interpolation, capped at gain"
        )

    def check_history(self, other: Self) -> None:
        """Require matching assessment designs before separate historical readback."""
        a, b = map(EvidenceDescriptor.model_validate, (self, other))
        fields = {"metric", "baseline", "unit", "lead_us", "attempted", "rows", "units", "design"}
        if not a.design or not a.usable or not b.usable:
            raise ValueError("unverified assessment design or draws")
        if a.model_dump(include=fields) != b.model_dump(include=fields):
            raise ValueError("incompatible study designs")

    def require_match(self, other: Self) -> None:
        """Also require the same verified development observations and reference values."""
        self.check_history(other)
        if not self.matched_basis or self.matched_basis != other.matched_basis:
            raise ValueError("incompatible or unverified comparison panels")
