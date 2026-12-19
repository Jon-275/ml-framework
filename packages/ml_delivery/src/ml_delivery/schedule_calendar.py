"""Derive daily instants and identities without opening the scheduling journal."""

from datetime import UTC, date, datetime, time, timedelta
from typing import Protocol
from zoneinfo import ZoneInfo

from ml_contracts import canonical_digest


class Schedule(Protocol):
    """Calendar inputs shared by job and model schedules."""

    @property
    def timezone(self) -> str:
        """Return the IANA time zone."""
        ...

    @property
    def starts_at(self) -> datetime:
        """Return the first eligible instant."""
        ...

    @property
    def local_hour(self) -> int:
        """Return the scheduled local hour."""
        ...

    @property
    def local_minute(self) -> int:
        """Return the scheduled local minute."""
        ...

    def digest(self) -> str:
        """Identify the complete schedule including its job definition."""
        ...


def due_on(day: date, spec: Schedule) -> datetime:
    """The UTC instant of the schedule's local time on ``day`` (DST-safe)."""
    zone = ZoneInfo(spec.timezone)
    local = datetime.combine(day, time(spec.local_hour, spec.local_minute))
    # Earlier fold for repeated times; shift a nonexistent time to first valid minute.
    for offset in range(181):
        candidate = (local + timedelta(minutes=offset)).replace(tzinfo=zone, fold=0)
        utc = candidate.astimezone(UTC)
        if utc.astimezone(zone).replace(tzinfo=None) == candidate.replace(tzinfo=None):
            return utc
    raise ValueError("could not resolve local schedule time")


def first_due(spec: Schedule) -> datetime:
    """The first due instant at or after ``starts_at``."""
    day = spec.starts_at.astimezone(ZoneInfo(spec.timezone)).date()
    due = due_on(day, spec)
    return due if due >= spec.starts_at else due_on(day + timedelta(days=1), spec)


def next_due(previous: datetime, spec: Schedule) -> datetime:
    """The due instant on the local day after ``previous``."""
    day = previous.astimezone(ZoneInfo(spec.timezone)).date() + timedelta(days=1)
    return due_on(day, spec)


def occurrence_id(spec: Schedule, due: datetime) -> str:
    """The stable id of the occurrence of ``spec`` due at ``due``."""
    return (
        "occ-"
        + canonical_digest({"schedule": spec.digest(), "due": due.astimezone(UTC).isoformat()})[:32]
    )
