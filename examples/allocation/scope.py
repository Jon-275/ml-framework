"""Synthetic planning decisions. Times are UTC, intervals are half-open."""

from datetime import datetime, timedelta
from typing import Annotated, Literal, Self

from ml_contracts.base import Contract
from pydantic import AfterValidator, ConfigDict, Field, model_validator


def _utc(value: datetime) -> datetime:
    """Require an explicit UTC offset for every source and decision clock."""
    if value.utcoffset() != timedelta():
        raise ValueError("expected UTC")
    return value


Time = Annotated[datetime, AfterValidator(_utc)]
Key = Annotated[str, Field(pattern=r"^\S+$", max_length=128)]
Layer = Literal["layout", "membership", "staff", "primary"]


class Interval(Contract):
    """A dated fixture record."""

    model_config = ConfigDict(hide_input_in_errors=True)
    start: Time
    end: Time

    @model_validator(mode="after")
    def ordered(self) -> Self:
        """Reject empty periods."""
        if self.start >= self.end:
            raise ValueError("empty period")
        return self


class Scope(Interval):
    """One decision. A missing baseline denotes only an empty new market."""

    decision: Key
    planner: Key
    market: Key
    cutoff: Time
    mode: Literal["new", "review", "fixed", "direct"]
    baseline: Key | None
    pool: tuple[Key, ...] = ()
    excluded: tuple[Key, ...] = ()

    @model_validator(mode="after")
    def check_scope(self) -> Self:
        """Reject mixed modes, ambiguous rosters and hindsight."""
        if (self.mode == "new") != (self.baseline is None) or self.cutoff > self.start:
            raise ValueError("inconsistent baseline or cutoff")
        if (self.mode == "direct") != bool(self.pool) or any(
            len(keys) != len(set(keys)) for keys in (self.pool, self.excluded)
        ):
            raise ValueError("invalid owner pool or exclusions")
        return self

    @property
    def layers(self) -> tuple[Layer, ...]:
        """Return the mutable decisions in planning order."""
        if self.mode == "direct":
            return ("primary",)
        if self.mode == "fixed":
            return ("staff", "primary")
        return ("layout", "membership", "staff", "primary")

    def authorize(self, layer: str) -> None:
        """Refuse attempts to edit fixed decisions."""
        if layer not in self.layers:
            raise ValueError("decision layer locked")
