"""Check an entire source against independent expectations before exposing its rows."""

from __future__ import annotations

import re
from collections.abc import Callable, Generator
from contextlib import closing, suppress
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from typing import Annotated, Protocol, Self

import numpy as np
import pandas as pd
from ml_contracts import Contract, DatasetSpec
from ml_contracts.base import Digest, FrozenTextMap, Identifier, NonEmpty, PositiveInt, distinct
from ml_contracts.intake import ControlTotal
from pydantic import Field, TypeAdapter, model_validator

from .data import normalize, table_digest
from .timestamps import EvidenceTime

_TIME = TypeAdapter(EvidenceTime)
_NUMBER = re.compile(r"-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]{1,3})?")


class BatchSource(Protocol):
    """Provide provisional, unconverted cells from one source revision."""

    def batches(self, spec: DatasetSpec, *, batch_size: int) -> Generator[pd.DataFrame, None, None]:
        """Yield nonempty frames of at most batch_size rows. Release resources on close."""
        ...


class SourceDeclaration(Contract):
    """Producer statement supplied separately from the consumer's expectations."""

    source_version: NonEmpty
    preparation_revision: Identifier
    units: FrozenTextMap

    @model_validator(mode="after")
    def meaningful(self) -> Self:
        """Reject blank revision and unit labels."""
        if not self.source_version.strip() or any(not unit.strip() for unit in self.units.values()):
            raise ValueError("missing source version or unit")
        return self


class Expectations(Contract):
    """Owner-approved controls, optionally including a retained logical table digest."""

    dataset: DatasetSpec
    declaration: SourceDeclaration
    expected_rows: PositiveInt
    controls: Annotated[tuple[ControlTotal, ...], Field(min_length=1)]
    logical_digest: Digest | None = None

    @model_validator(mode="after")
    def coherent(self) -> Self:
        """Check complete physical units and unique numeric controls."""
        columns = {c.name: c.dtype for c in self.dataset.columns}
        units = self.declaration.units
        if units.keys() != columns.keys():
            raise ValueError("declare a unit for each column")
        if any(dtype == "datetime" and units[k] != "UTC" for k, dtype in columns.items()):
            raise ValueError("use UTC for timestamps")
        for feature in self.dataset.feature_specs():
            if feature.unit is not None and units[feature.name] != feature.unit:
                raise ValueError("unit differs from feature schema")
        distinct(tuple(c.column for c in self.controls), "controls")
        for control in self.controls:
            if columns.get(control.column) not in ("integer", "float"):
                raise ValueError("control requires a numeric column")
            if len(control.expected) > 1024:
                raise ValueError("control total is too long")
        return self


@dataclass(frozen=True)
class Reconciled:
    """Verified in-memory rows that can be read again without reopening the source."""

    logical_digest: str
    expectations_digest: str
    dataset_digest: str
    rows: int
    _frame: pd.DataFrame = field(repr=False, compare=False)

    def read(self, spec: DatasetSpec) -> pd.DataFrame:
        """Return a fresh copy after checking the requested contract and stored rows."""
        if spec.digest() != self.dataset_digest:
            raise ValueError("dataset specification changed")
        frame = self._frame.copy(deep=True)
        if table_digest(frame, spec) != self.logical_digest:
            raise ValueError("reconciled data or dataset specification changed")
        return frame


class _Mismatch(ValueError):
    """A fixed diagnostic that contains no information from the source."""


def _number(value: object, dtype: str, controlled: bool) -> Fraction:
    """Check raw decimal precision before conversion and sum without context rounding."""
    if isinstance(value, float | np.floating) and (dtype == "integer" or controlled):
        raise _Mismatch("use integer or decimal storage for exact values")
    text = str(value)
    if len(text) > 512 or not _NUMBER.fullmatch(text):
        raise _Mismatch("invalid numeric value")
    exact = Decimal(text)
    if dtype == "float" and Decimal(str(float(exact))) != exact:
        raise _Mismatch("numeric conversion loses precision")
    return Fraction(exact)


def _check_batch(frame: pd.DataFrame, spec: DatasetSpec, totals: dict[str, Fraction]) -> None:
    """Validate physical cells before pandas can coerce precision or missing values."""
    if not frame.columns.is_unique or set(frame.columns) != {c.name for c in spec.columns}:
        raise _Mismatch("source columns differ from the dataset")
    rules = {f.name: f for f in spec.feature_specs()} if spec.feature_schema else {}
    for column in spec.columns:
        name = column.name
        rule = rules.get(name)
        for value in frame[name]:
            if value is None or (
                rule is not None and isinstance(value, str) and rule.is_missing(value)
            ):
                if name in totals:
                    raise _Mismatch("missing control value")
                continue
            if name in spec.primary_key and isinstance(value, str) and not value.strip():
                raise _Mismatch("blank primary key")
            if column.dtype in ("integer", "float"):
                amount = _number(value, column.dtype, name in totals)
                if name in totals:
                    totals[name] += amount
            elif column.dtype == "datetime":
                _TIME.validate_python(value)


def consume_batches(
    source: BatchSource,
    declared: SourceDeclaration,
    expected: Expectations,
    batch_size: int,
    accept: Callable[[pd.DataFrame], None],
) -> None:
    """Send provisional frames to a private sink. Discard all on any failure.

    The sink must check global keys and the logical digest before releasing rows.
    Only a normal return confirms closure, counts and control totals.
    """
    if type(batch_size) is not int or batch_size <= 0:
        raise _Mismatch("batch size must be a positive integer")
    expected = Expectations.model_validate(expected)
    if SourceDeclaration.model_validate(declared) != expected.declaration:
        raise _Mismatch("source revision or units differ from expectations")
    spec = expected.dataset
    totals = {c.column: Fraction(0) for c in expected.controls}
    count = 0
    with closing(source.batches(spec, batch_size=batch_size)) as batches:
        for frame in batches:
            if not 0 < len(frame) <= batch_size:
                raise _Mismatch("invalid source batch size")
            count += len(frame)
            if count > expected.expected_rows:
                raise _Mismatch("source row count mismatch")
            _check_batch(frame, spec, totals)
            accept(normalize(frame, spec))
    if count != expected.expected_rows:
        raise _Mismatch("source row count mismatch")
    for control in expected.controls:
        if totals[control.column] != Fraction(Decimal(control.expected)):
            raise _Mismatch("control total mismatch")


def _reconcile(
    source: BatchSource, declared: SourceDeclaration, expected: Expectations, batch_size: int
) -> Reconciled:
    """Combine provisional rows only after clean source closure."""
    frames: list[pd.DataFrame] = []
    consume_batches(source, declared, expected, batch_size, frames.append)
    spec = expected.dataset
    combined = normalize(pd.concat(frames, ignore_index=True), spec)
    digest = table_digest(combined, spec)
    if expected.logical_digest is not None and digest != expected.logical_digest:
        raise _Mismatch("logical table digest mismatch")
    return Reconciled(digest, expected.digest(), spec.digest(), len(combined), combined)


def reconcile(
    source: BatchSource,
    declared: SourceDeclaration,
    expected: Expectations,
    *,
    batch_size: int = 4096,
) -> Reconciled:
    """Read a complete table in memory. Return checked rows or raise a safe ValueError.

    The caller supplies the producer declaration and separate owner expectations.
    The batch size limits each read. The complete table must fit in memory.
    """
    # Third-party drivers have unrelated exception types. Translate every ordinary
    # failure after leaving the handler so exception chains cannot quote private cells.
    message = "source read or validation failed"
    with suppress(Exception):
        try:
            return _reconcile(source, declared, expected, batch_size)
        except _Mismatch as mismatch:
            message = str(mismatch)
    raise ValueError(message)
