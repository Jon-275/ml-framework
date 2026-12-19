"""Training-only distributions with independent disclosure checks for each table."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd
from ml_contracts import DatasetSpec

MIN_SUPPORT = 10
_MAX_MONTHS = 120
_MAX_GROUPS = 50


class InvalidGroup(ValueError):
    """The requested dimension cannot be used for categorical coverage."""

    message = "Choose a non-key string or boolean feature available at decision time."


def _check_group(spec: DatasetSpec, name: str) -> None:
    """Restrict grouping to one non-key feature observed at the decision time."""
    keys = {*spec.primary_key, *spec.entity_columns, spec.target, spec.time_column}
    # The embedded feature schema already excludes its own key and event time.
    if (
        name in spec.features
        and name not in keys
        and any(
            c.name == name and c.dtype in ("string", "boolean") and c.availability == "at_origin"
            for c in spec.columns
        )
    ):
        return
    raise InvalidGroup(InvalidGroup.message)


def _months(series: pd.Series) -> Iterator[str | None]:
    """Use the UTC instants already normalized for splitting."""
    for instant in series:
        yield None if pd.isna(instant) else f"{instant.year:04d}-{instant.month:02d}"


@dataclass
class _Cell:
    """Count every observation and deduplicate complete entity identities within a cell."""

    rows: int = 0
    entities: set[str] = field(default_factory=set)


def _distribution(
    dimension: Literal["month", "group"],
    values: Iterable[str | bool | None],
    identities: tuple[str, ...] | None,
    rows: int,
) -> dict[str, Any]:
    """Omit the whole distribution if a small cell could be recovered by subtraction."""
    limit = _MAX_MONTHS if dimension == "month" else _MAX_GROUPS
    cells: dict[str | bool | None, _Cell] = {}
    for i, value in enumerate(values):
        if value not in cells:
            if len(cells) == limit:
                return {
                    "status": "withheld",
                    "reason": "too_many_cells",
                    "action": f"Review the {dimension} definition with the owner. "
                    f"The display limit is {limit} cells.",
                }
            cells[value] = _Cell()
        cell = cells[value]
        cell.rows += 1
        if identities is not None:
            cell.entities.add(identities[i])
    if sum(c.rows for c in cells.values()) != rows:
        raise ValueError("coverage does not reconcile to training rows")
    # The split preserves canonical primary-key order. Assign local group numbers
    # in that order without exposing category values or reusable hashes.
    ordered = list(cells)
    if dimension == "month":
        ordered.sort(key=lambda key: (key is None, str(key)))
    unit = "entities" if identities is not None else "rows"
    result = []
    number = 0
    for key in ordered:
        cell = cells[key]
        support = len(cell.entities) if identities is not None else cell.rows
        if support < MIN_SUPPORT:
            return {
                "status": "withheld",
                "reason": "low_support",
                "action": f"Every {dimension} needs at least {MIN_SUPPORT} training {unit}. "
                "Review coverage with the data owner. Keep audit outcomes reserved.",
            }
        reference: str | bool | int | None = key
        if dimension == "group" and key is not None:
            number += 1
            reference = number
        result.append({dimension: reference, "rows": cell.rows, "support": support})
    return {"status": "shown", "cells": result}


def training_coverage(
    train: pd.DataFrame,
    spec: DatasetSpec,
    identities: tuple[str, ...] | None,
    *,
    group_by: str | None,
) -> dict[str, Any]:
    """Summarize observed months and an optional feature from the actual training split."""
    if identities is not None and len(identities) != len(train):
        raise ValueError("training identities do not match the row count")
    months: dict[str, Any] = {"status": "unavailable"}
    groups: dict[str, Any] = {"status": "not_requested"}
    if group_by is not None:
        _check_group(spec, group_by)
        values = (None if pd.isna(v) else v for v in train[group_by])
        groups = _distribution("group", values, identities, len(train))
    if spec.time_column is not None:
        months = _distribution("month", _months(train[spec.time_column]), identities, len(train))
    return {
        "time_column": spec.time_column,
        "group_by": group_by,
        "months": months,
        "groups": groups,
        "withheld": sum(table["status"] == "withheld" for table in (months, groups)),
    }
