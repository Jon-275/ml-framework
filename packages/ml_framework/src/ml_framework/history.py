"""Reconstruct feature values known at historical decision times."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated

from ml_contracts.base import ColumnName, Contract, canonical_digest, distinct
from pydantic import AfterValidator, AwareDatetime, BeforeValidator, ConfigDict, Field, TypeAdapter


def _utc(value: datetime) -> datetime:
    """Compare instants in UTC, including the repeated hour at a clock change."""
    if getattr(value, "nanosecond", 0):
        raise ValueError("history requires microsecond precision or coarser")
    return value.astimezone(UTC)


def _precision(value: object) -> object:
    """Reject fractional seconds the JSON datetime parser would truncate."""
    if isinstance(value, str):
        if not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?"
            r"(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)",
            value,
        ):
            raise ValueError("use ISO timestamps with timezone and at most six fractional digits")
        return datetime.fromisoformat(value)
    return value


Time = Annotated[AwareDatetime, BeforeValidator(_precision), AfterValidator(_utc)]
Text = Annotated[str, Field(pattern=r"\S")]
Key = Annotated[tuple[Text | int, ...], Field(min_length=1)]


class _Record(Contract):
    """Keep private data out of validation error messages."""

    model_config = ConfigDict(hide_input_in_errors=True)
    entity: Key


class Query(_Record):
    """A uniquely keyed observation with an inclusive decision cutoff."""

    key: Key
    cutoff: Time


class Fact(_Record):
    """A feature version with both business and source availability times."""

    feature: ColumnName
    effective_at: Time
    known_at: Time
    value: str | int | float | bool | None


@dataclass(frozen=True)
class HistoricalRow:
    """One observation with one match per requested feature in declared order."""

    query: Query
    matches: tuple[Fact | None, ...]


@dataclass(frozen=True)
class History:
    """A reproducible reconstruction with its immutable source revision."""

    rows: tuple[HistoricalRow, ...]
    features: tuple[str, ...]
    source_revision: str
    digest: str


def build_history(
    queries: Iterable[Query],
    facts: Iterable[Fact],
    *,
    features: tuple[str, ...],
    source_revision: str,
) -> History:
    """Select the latest effective version already known at each cutoff.

    A correction supersedes earlier knowledge of the same effective time.
    Missing observations retain a slot even if no matching fact exists.
    Input iteration order never breaks ties or affects the digest.
    """
    observations = tuple(Query.model_validate(q) for q in queries)
    records = tuple(Fact.model_validate(f) for f in facts)
    if not observations or not features:
        raise ValueError("supply observations and requested features")
    TypeAdapter(tuple[ColumnName, ...]).validate_python(features, strict=True)
    TypeAdapter(Text).validate_python(source_revision, strict=True)
    distinct(features, "features")
    width = len(observations[0].entity)
    if any(len(q.entity) != width for q in observations) or any(
        len(f.entity) != width for f in records
    ):
        raise ValueError("inconsistent entity key width")
    if len({q.key for q in observations}) != len(observations):
        raise ValueError("duplicate observation key")
    if len({(f.entity, f.feature, f.effective_at, f.known_at) for f in records}) != len(records):
        raise ValueError("ambiguous feature version")

    # A record becomes visible only after both clocks reach its timestamp.
    ordered = sorted(records, key=lambda f: max(f.effective_at, f.known_at))
    cursor = 0
    latest: dict[tuple[Key, str], Fact] = {}
    rows: dict[Key, HistoricalRow] = {}
    for query in sorted(observations, key=lambda q: q.cutoff):
        while cursor < len(ordered):
            item = ordered[cursor]
            if max(item.effective_at, item.known_at) > query.cutoff:
                break
            cursor += 1
            key = item.entity, item.feature
            old = latest.get(key)
            if old is None or (item.effective_at, item.known_at) > (old.effective_at, old.known_at):
                latest[key] = item
        rows[query.key] = HistoricalRow(
            query, tuple(latest.get((query.entity, name)) for name in features)
        )
    digest = canonical_digest(
        {
            "method": "point-in-time-v1",
            "revision": source_revision,
            "features": list(features),
            "queries": [*sorted(q.digest() for q in observations)],
            "facts": [*sorted(f.digest() for f in records)],
        }
    )
    return History(tuple(rows[q.key] for q in observations), features, source_revision, digest)
