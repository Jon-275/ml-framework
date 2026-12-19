"""Select complete fiscal closes at an origin or against explicit review revisions."""

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import pairwise
from typing import Annotated, Self

from ml_contracts import Contract, canonical_digest
from ml_contracts.base import PositiveInt
from ml_contracts.timestamps import EvidenceTime
from pydantic import (
    AfterValidator,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationInfo,
    field_validator,
    model_validator,
)


def _utc(value: datetime) -> datetime:
    """Compare actual instants, including the two occurrences of a repeated local time."""
    return value.astimezone(UTC)


_Time = Annotated[EvidenceTime, AfterValidator(_utc)]
_Name = Annotated[str, Field(pattern=r"\S", min_length=1, max_length=256)]
_Names = Annotated[tuple[_Name, ...], Field(min_length=1)]
_PRIVATE = ConfigDict(hide_input_in_errors=True, strict=True)
_TIME = TypeAdapter(_Time, config=_PRIVATE)
_NAMES = TypeAdapter(_Names, config=_PRIVATE)


class _Record(Contract):
    """Use strict frozen records and omit private input values from validation messages."""

    model_config = _PRIVATE

    @model_validator(mode="before")
    @classmethod
    def declared_fields(cls, value: object, info: ValidationInfo) -> object:
        """Reject unknown keys before validation can expose them in error paths."""
        if not isinstance(value, Mapping):
            return value
        if any(key not in cls.model_fields for key in value):
            raise ValueError("unexpected fiscal field")
        # A before validator materializes JSON arrays as lists. Keep Python inputs strict.
        if info.mode == "json":
            return {k: tuple(v) if isinstance(v, list) else v for k, v in value.items()}
        return value


class Unit(_Record):
    """One declared reporting basis and integer monetary scale for the panel."""

    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")]
    basis: _Name = Field(repr=False)
    minor_per_major: PositiveInt


class Period(_Record):
    """A consumer-defined interval including start and excluding end."""

    label: _Name = Field(repr=False)
    start: _Time
    end: _Time

    @model_validator(mode="after")
    def ordered(self) -> Self:
        """Reject empty and reversed intervals."""
        if self.start >= self.end:
            raise ValueError("period end must follow start")
        return self


class FiscalCalendar(_Record):
    """The complete calendar and series roster expected independently of source data."""

    periods: Annotated[tuple[Period, ...], Field(min_length=1)] = Field(repr=False)
    series: _Names = Field(repr=False)
    unit: Unit

    @model_validator(mode="after")
    def complete(self) -> Self:
        """Preserve the stated order even when period labels do not sort chronologically."""
        if len(set(self.series)) != len(self.series):
            raise ValueError("repeated series")
        if len({p.label for p in self.periods}) != len(self.periods):
            raise ValueError("repeated period")
        if any(a.end != b.start for a, b in pairwise(self.periods)):
            raise ValueError("periods must be contiguous and ordered")
        return self


class Amount(_Record):
    """One signed integer amount expressed in the declared minor units."""

    series: _Name = Field(repr=False)
    value: int = Field(repr=False)


class Close(_Record):
    """One complete signed version of a period, including unchanged series."""

    period: _Name = Field(repr=False)
    revision: _Name = Field(repr=False)
    signed_at: _Time
    known_at: _Time
    unit: Unit
    amounts: tuple[Amount, ...] = Field(repr=False)

    @field_validator("amounts")
    @classmethod
    def order_series(cls, amounts: tuple[Amount, ...]) -> tuple[Amount, ...]:
        """Make a permutation of source rows immaterial to the digest."""
        return tuple(sorted(amounts, key=lambda a: a.series))


class CloseHistory(_Record):
    """A single immutable extract with its own revision, separate from period revisions."""

    source_revision: _Name = Field(repr=False)
    closes: tuple[Close, ...] = Field(repr=False)

    @field_validator("closes")
    @classmethod
    def order_versions(cls, closes: tuple[Close, ...]) -> tuple[Close, ...]:
        """Order versions by availability within each period, never by revision name."""
        return tuple(sorted(closes, key=lambda c: (c.period, c.known_at)))


@dataclass(frozen=True)
class Selection:
    """A complete view in fiscal order with independent source and selected-value digests."""

    closes: tuple[Close, ...] = field(repr=False)
    cutoff: datetime
    source_digest: str
    selection_digest: str


def forecast_targets(
    calendar: FiscalCalendar, *, issued_at: datetime, first: str, horizon: int
) -> tuple[str, ...]:
    """Count declared periods from the first target. Refuse late issues and short calendars."""
    calendar = FiscalCalendar.model_validate(calendar)
    issued_at = _TIME.validate_python(issued_at)
    labels = [p.label for p in calendar.periods]
    if type(horizon) is not int or horizon < 1 or not isinstance(first, str) or first not in labels:
        raise ValueError("expected a declared first target and positive horizon")
    index = labels.index(first)
    if issued_at >= calendar.periods[index].start:
        raise ValueError("issue before the first target starts")
    if index + horizon > len(labels):
        raise ValueError("calendar does not cover the requested horizon")
    return tuple(labels[index : index + horizon])


def _index(calendar: FiscalCalendar, history: CloseHistory) -> dict[str, list[Close]]:
    """Validate the whole extract before making any period available."""
    ends = {p.label: p.end for p in calendar.periods}
    expected = Counter(calendar.series)
    seen: set[tuple[str, str]] = set()
    versions: dict[str, list[Close]] = defaultdict(list)
    for close in history.closes:
        if close.period not in ends or close.unit != calendar.unit:
            raise ValueError("undeclared period or different reporting unit")
        if not ends[close.period] <= close.signed_at <= close.known_at:
            raise ValueError("expected period end, signing and availability in order")
        key = (close.period, close.revision)
        if key in seen:
            raise ValueError("repeated period revision")
        seen.add(key)
        group = versions[close.period]
        if group and (
            group[-1].known_at >= close.known_at or group[-1].signed_at >= close.signed_at
        ):
            raise ValueError("ambiguous close chronology")
        supplied = Counter(a.series for a in close.amounts)
        if expected != supplied:
            missing = (expected - supplied).total()
            repeated = sum(count - 1 for count in supplied.values())
            extra = len(supplied.keys() - expected.keys())
            raise ValueError(
                f"close withheld: {missing} missing, {repeated} repeated, {extra} extra series"
            )
        group.append(close)
    return versions


def _select(
    calendar: FiscalCalendar,
    history: CloseHistory,
    periods: tuple[str, ...],
    cutoff: datetime,
    revisions: tuple[str, ...] | None,
) -> Selection:
    """Return every requested close or fail with aggregate counts only."""
    calendar = FiscalCalendar.model_validate(calendar)
    history = CloseHistory.model_validate(history)
    periods = _NAMES.validate_python(periods)
    cutoff = _TIME.validate_python(cutoff)
    labels = tuple(p.label for p in calendar.periods)
    if periods[0] not in labels:
        raise ValueError("undeclared first period")
    start = labels.index(periods[0])
    if labels[start : start + len(periods)] != periods:
        raise ValueError("request contiguous periods in calendar order")
    versions = _index(calendar, history)
    selected = []
    missing = unavailable = 0
    for index, period in enumerate(periods):
        candidates = versions.get(period, [])
        if revisions is not None:
            candidates = [c for c in candidates if c.revision == revisions[index]]
        if not candidates:
            missing += 1
            continue
        eligible = [c for c in candidates if c.known_at <= cutoff]
        if not eligible:
            unavailable += 1
            continue
        selected.append(eligible[-1])
    if missing or unavailable:
        raise ValueError(f"closes withheld: {missing} missing, {unavailable} unavailable at cutoff")
    digest = canonical_digest(
        {
            "calendar": calendar.digest(),
            "cutoff": cutoff.isoformat(),
            "policy": "pinned" if revisions is not None else "latest",
            "closes": [c.digest() for c in selected],
        }
    )
    return Selection(tuple(selected), cutoff, history.digest(), digest)


def history_at(
    calendar: FiscalCalendar, history: CloseHistory, *, periods: tuple[str, ...], origin: datetime
) -> Selection:
    """Take the latest complete version known by the forecast origin for each requested period.

    Raises ValueError on an invalid extract, missing periods or unavailable history.
    """
    return _select(calendar, history, periods, origin, None)


def review_at(
    calendar: FiscalCalendar,
    history: CloseHistory,
    *,
    periods: tuple[str, ...],
    revisions: tuple[str, ...],
    cutoff: datetime,
) -> Selection:
    """Require one pinned revision per period, in the same order, known by the review cutoff.

    Raises ValueError instead of substituting a later version or dropping a period.
    """
    revisions = _NAMES.validate_python(revisions)
    if len(revisions) != len(_NAMES.validate_python(periods)):
        raise ValueError("supply one revision per period")
    return _select(calendar, history, periods, cutoff, revisions)
