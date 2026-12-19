"""Reconstruct feature values known at historical decision times."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated

from ml_contracts import HistoryRecipe
from ml_contracts.base import ColumnName, Contract, canonical_digest, distinct
from pydantic import AfterValidator, ConfigDict, Field, TypeAdapter

from .timestamps import EvidenceTime


def _utc(value: datetime) -> datetime:
    """Normalize historical times for ordering and joins."""
    return value.astimezone(UTC)


Time = Annotated[EvidenceTime, AfterValidator(_utc)]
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
    return _select(observations, records, features, source_revision)


def _select(
    observations: tuple[Query, ...],
    records: tuple[Fact, ...],
    features: tuple[str, ...],
    source_revision: str,
) -> History:
    """Join validated inputs and preserve the original full-input digest."""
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


@dataclass(frozen=True)
class RecipeHistory:
    """Keep the original input evidence, selected facts and preparation identity."""

    recipe: HistoryRecipe
    history: History
    selection_digest: str
    digest: str


def _check_key(key: Key, types: tuple[str, ...]) -> None:
    """Compare each position without converting between numeric and text IDs."""
    if len(key) != len(types) or any(
        type(value) is not (int if kind == "integer" else str)
        for value, kind in zip(key, types, strict=True)
    ):
        raise ValueError("key width or type differs from the history recipe")


def _selection_digest(history: History, recipe: HistoryRecipe) -> str:
    """Check missing rules on winners only and bind each slot to its observation."""
    absent = null = 0
    rows = []
    for row in history.rows:
        matches: list[str | None] = []
        for fact in row.matches:
            if fact is None:
                absent += 1
                matches.append(None)
            else:
                if fact.value is None:
                    null += 1
                matches.append(fact.digest())
        rows.append(canonical_digest({"query": row.query.digest(), "matches": [*matches]}))
    errors = []
    if absent and recipe.absent == "reject":
        errors.append(f"absent={absent}")
    if null and recipe.null == "reject":
        errors.append(f"null={null}")
    if errors:
        raise ValueError("history recipe rejected cells: " + ", ".join(errors))
    return canonical_digest({"features": list(history.features), "rows": [*sorted(rows)]})


def build_recipe_history(
    queries: Iterable[Query],
    facts: Iterable[Fact],
    *,
    recipe: HistoryRecipe,
    source_revision: str,
    expected_digest: str | None = None,
) -> RecipeHistory:
    """Reconstruct historical features under a frozen recipe.

    Supply the revision observed by the reader. On replay, pass the previously
    retained preparation digest. Invalid inputs, rejected cells and evidence
    mismatches raise ValueError. Read errors propagate without a partial result.
    """
    recipe = HistoryRecipe.model_validate(recipe)
    if not isinstance(source_revision, str) or source_revision != recipe.source_revision:
        raise ValueError("source revision differs from the history recipe")
    observations = tuple(Query.model_validate(q) for q in queries)
    records = tuple(Fact.model_validate(f) for f in facts)
    for query in observations:
        _check_key(query.key, recipe.observation_key)
        _check_key(query.entity, recipe.entity_key)
    for record in records:
        _check_key(record.entity, recipe.entity_key)
    history = _select(observations, records, recipe.features, source_revision)
    selection = _selection_digest(history, recipe)
    digest = canonical_digest(
        {"recipe": recipe.digest(), "input": history.digest, "selection": selection}
    )
    if expected_digest is not None and expected_digest != digest:
        raise ValueError("history digest differs from retained evidence")
    return RecipeHistory(recipe, history, selection, digest)
