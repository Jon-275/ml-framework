"""Canonical tabular data and deterministic split membership."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol

import numpy as np
import pandas as pd
from ml_contracts import DatasetSpec

from . import validation


class DataSource(Protocol):
    def read(self, spec: DatasetSpec) -> pd.DataFrame: ...


def scalar(value: object) -> object:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float | np.floating) and np.isnan(value):
        return None
    if isinstance(value, pd.Timestamp | datetime):
        return pd.Timestamp(value).tz_convert("UTC").isoformat(timespec="microseconds")
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and value == 0:
        return 0.0
    return value


def row_key(values: tuple[object, ...]) -> str:
    return json.dumps(
        [scalar(v) for v in values], separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def normalize(frame: pd.DataFrame, spec: DatasetSpec) -> pd.DataFrame:
    """Normalize explicit CSV/database types, then validate keys and finite values.

    Feature availability declarations are checked by contracts; real historical
    point-in-time joins require a later feature adapter, not this normalizer.

    With an embedded feature schema, a feature value that schema counts as
    missing (blank text in a numeric or categorical column, as
    ``FeatureSchema.validate_rows`` reads it) is a null before the column's
    checks, so the missing policy, not a type error, decides it.
    """
    names = [c.name for c in spec.columns]
    if not frame.columns.is_unique or set(frame.columns) != set(names):
        raise ValueError("input columns do not match dataset contract")
    result = frame[names].copy().reset_index(drop=True)
    missing_rules = (
        {feature.name: feature for feature in spec.feature_specs()}
        if spec.feature_schema is not None
        else {}
    )
    for column in spec.columns:
        values = result[column.name]
        rule = missing_rules.get(column.name)
        if rule is not None:
            values = pd.Series(
                [None if rule.is_missing(value) else value for value in values],
                index=values.index,
                dtype="object",
            )
        if not column.nullable and values.isna().any():
            raise ValueError(f"non-null column contains missing values: {column.name}")
        converted: list[object] = []
        for value in values:
            if pd.isna(value):
                converted.append(None if column.dtype == "string" else np.nan)
                continue
            if column.dtype in ("integer", "float"):
                if isinstance(value, bool | np.bool_):
                    raise ValueError("boolean value supplied for numeric column")
                if column.dtype == "integer":
                    number = int(value)
                    if str(number) != str(value) and not (
                        isinstance(value, float | np.floating) and value == number
                    ):
                        raise ValueError("integer column contains fractional or invalid values")
                    if not -(2**63) <= number < 2**63:
                        raise ValueError("integer outside signed 64-bit range")
                    converted.append(number)
                else:
                    number_float = float(value)
                    if not math.isfinite(number_float):
                        raise ValueError("nonfinite numeric value")
                    converted.append(number_float)
            elif column.dtype == "datetime":
                timestamp = pd.Timestamp(value)
                if timestamp.tzinfo is None:
                    raise ValueError("dataset timestamps must include an explicit timezone")
                if timestamp.nanosecond != 0:
                    raise ValueError("timestamps finer than microseconds are not supported")
                converted.append(timestamp.tz_convert("UTC"))
            elif column.dtype == "boolean":
                if isinstance(value, bool | np.bool_):
                    converted.append(bool(value))
                elif isinstance(value, str) and value.lower() in ("true", "false"):
                    converted.append(value.lower() == "true")
                else:
                    raise ValueError("boolean column requires booleans or true/false CSV values")
            elif column.dtype == "string":
                if not isinstance(value, str):
                    raise ValueError("string column contains non-string values")
                converted.append(value)
        if column.dtype == "datetime":
            result[column.name] = pd.to_datetime(pd.Series(converted), utc=True)
        elif column.dtype == "integer":
            # A list containing np.nan can be inferred as float before Int64,
            # rounding distinct integers above 2**53 to the same value.
            result[column.name] = pd.Series(np.asarray(converted, dtype=object), dtype="Int64")
        elif column.dtype == "float":
            result[column.name] = pd.Series(converted, dtype="float64")
        elif column.dtype == "boolean":
            result[column.name] = pd.Series(converted, dtype="boolean")
        else:
            result[column.name] = pd.Series(converted, dtype="object")
    if result.empty:
        raise ValueError("empty dataset")
    if result[list(spec.primary_key)].isna().any().any():
        raise ValueError("null primary key")
    if result.duplicated(list(spec.primary_key)).any():
        raise ValueError("duplicate primary key")
    return result.sort_values(list(spec.primary_key), kind="stable").reset_index(drop=True)


def table_digest(frame: pd.DataFrame, spec: DatasetSpec) -> str:
    """Hash normalized rows in full primary key order."""
    rows = normalize(frame, spec).itertuples(index=False, name=None)
    return ordered_digest((row_key(row) for row in rows), spec)


def ordered_digest(rows: Iterable[str], spec: DatasetSpec) -> str:
    """Hash canonical row strings after the caller establishes key order and uniqueness."""
    digest = hashlib.sha256(b"ml-logical-rows-v1\n" + spec.digest().encode() + b"\n")
    for row in rows:
        digest.update(row.encode("utf-8") + b"\n")
    return digest.hexdigest()


def keys(frame: pd.DataFrame, spec: DatasetSpec) -> list[str]:
    """Encode the selected primary key columns in the original row order."""
    return [
        row_key(row) for row in frame[list(spec.primary_key)].itertuples(index=False, name=None)
    ]


@dataclass(frozen=True)
class DatasetSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    digest: str


def split_dataset(frame: pd.DataFrame, spec: DatasetSpec) -> DatasetSplit:
    """Partition a dataset into train, validation and test frames, with a digest.

    The strategy orders the split units: distinct timestamps (``temporal``),
    entities in a seeded shuffle (``entity``), rows by key (``ordered``) or rows
    in a seeded shuffle (``random``). The first units train, the next validate
    and the last test. The row assignment comes from
    :func:`ml_framework.validation.splits`, as two ordered holdouts over the unit
    positions: training against the held-out units, then validation against
    test. So a temporal split purges ``label_horizon`` exactly as every CV fold
    does: a row is kept only when its label window ends before the next
    partition begins.

    Raises:
        ValueError: Any missing timestamp in a temporal split, fewer than two
            training units, or a purge that leaves fewer than two training
            periods or no validation period.
    """
    return _partition(normalize(frame, spec), spec)


def require_temporal_times(frame: pd.DataFrame, spec: DatasetSpec) -> None:
    """Reject unknown periods before grouping or using normalized temporal evidence."""
    if spec.split.strategy == "temporal":
        assert spec.time_column is not None
        missing = frame[spec.time_column].isna().sum()
        if missing:
            raise ValueError(f"temporal split has {missing} missing observation timestamps")


def _partition(frame: pd.DataFrame, spec: DatasetSpec) -> DatasetSplit:
    """Assign already normalized rows, applying the declared purge once."""
    require_temporal_times(frame, spec)
    rng = np.random.default_rng(spec.split.seed)
    if spec.split.strategy == "temporal":
        assert spec.time_column is not None
        group_keys = frame[spec.time_column].map(lambda v: pd.Timestamp(v).isoformat()).tolist()
        groups = sorted(set(group_keys))
    elif spec.split.strategy == "entity":
        group_keys = [
            row_key(row)
            for row in frame[list(spec.entity_columns)].itertuples(index=False, name=None)
        ]
        groups = sorted(set(group_keys))
        groups = [groups[i] for i in rng.permutation(len(groups))]
    elif spec.split.strategy == "ordered":
        # normalize sorted the integer sequence key; it is not an event timestamp.
        group_keys = keys(frame, spec)
        groups = group_keys.copy()
    else:
        group_keys = keys(frame, spec)
        groups = [group_keys[i] for i in rng.permutation(len(group_keys))]
    n_valid = max(1, math.ceil(len(groups) * spec.split.validation_fraction))
    # Round the combined holdout once so growing temporal prefixes never move
    # the training boundary backwards when both holdout ceilings jump together.
    n_heldout = max(
        2, math.ceil(len(groups) * (spec.split.validation_fraction + spec.split.test_fraction))
    )
    n_valid = min(n_valid, n_heldout - 1)
    n_train = len(groups) - n_heldout
    if n_train < 2:
        raise ValueError("split must leave at least two training groups")
    # Only temporal splits look ahead; the contract refuses a horizon above 1
    # for the others, and 0 and 1 purge nothing.
    horizon = spec.split.label_horizon if spec.split.strategy == "temporal" else 0
    purge = max(horizon - 1, 0)
    if n_train - purge < 2 or n_valid - purge < 1:
        raise ValueError("label_horizon purge must leave two training and one validation period")
    position_of = {group: i for i, group in enumerate(groups)}
    position = np.array([position_of[key] for key in group_keys], dtype=np.int64)
    outer = validation.splits(
        len(position), time=position, label_horizon=horizon, test_size=n_heldout
    )[0]
    inner = validation.splits(
        len(outer.test),
        time=position[outer.test],
        label_horizon=horizon,
        test_size=n_heldout - n_valid,
    )[0]
    labels = np.full(len(position), "purged", dtype=object)
    labels[outer.train] = "train"
    labels[outer.test[inner.train]] = "validation"
    labels[outer.test[inner.test]] = "test"
    binding = "\n".join(
        f"{key}\t{label}" for key, label in zip(keys(frame, spec), labels, strict=True)
    )
    digest = hashlib.sha256(("ml-split-v1\n" + spec.digest() + "\n" + binding).encode()).hexdigest()
    return DatasetSplit(
        train=frame.loc[labels == "train"].reset_index(drop=True),
        validation=frame.loc[labels == "validation"].reset_index(drop=True),
        test=frame.loc[labels == "test"].reset_index(drop=True),
        digest=digest,
    )


def normalize_scoring(frame: pd.DataFrame, spec: DatasetSpec) -> pd.DataFrame:
    """Validate feature/key data without requiring or consuming target values."""
    if spec.target is None:
        return normalize(frame, spec)
    return normalize(frame.drop(columns=[spec.target], errors="ignore"), scoring_spec(spec))


def scoring_spec(spec: DatasetSpec) -> DatasetSpec:
    """Project the feature and identity schema for target-free inputs."""
    if spec.target is None:
        return spec
    payload = spec.model_dump(mode="json")
    payload["columns"] = [column for column in payload["columns"] if column["name"] != spec.target]
    payload["target"] = None
    return DatasetSpec.model_validate_json(json.dumps(payload))


@dataclass(frozen=True)
class Member:
    """Bind an observed key to a stage and its recorded label delivery time."""

    key: str
    unit: str
    observed: datetime
    mature: datetime
    source_row: int
    stage: str
    reason: str | None


@dataclass(frozen=True)
class Membership:
    """Immutable split shared by inspection, fit, scoring and reconciliation."""

    members: tuple[Member, ...]
    digest: str

    @property
    def purges(self) -> dict[int, str]:
        """Return a private map of rejected fold assignments by CSV record number."""
        return {m.source_row: m.reason for m in self.members if m.reason}

    @property
    def counts(self) -> dict[str, int]:
        """Account for every source record once, even when no purge was necessary."""
        counts = {"purged": 0}
        for member in self.members:
            counts[member.stage] = counts.get(member.stage, 0) + 1
        return counts

    def select(self, frame: pd.DataFrame, spec: DatasetSpec, *stages: str) -> pd.DataFrame:
        """Align the complete feature table by key before selecting the permitted rows."""
        rows = normalize(frame, scoring_spec(spec))
        positions = {key: i for i, key in enumerate(keys(rows, spec))}
        if positions.keys() != {m.key for m in self.members}:
            raise ValueError("incomplete partition coverage")
        selected = [positions[m.key] for m in self.members if m.stage in stages]
        if not selected:
            raise ValueError("missing partition")
        return rows.iloc[selected].reset_index(drop=True)


class InvalidCalibration(ValueError):
    """The requested development tail cannot support calibration."""


def partition(
    frame: pd.DataFrame,
    spec: DatasetSpec,
    maturities: dict[str, tuple[int, datetime]],
    gap_hours: int = 0,
    calibration_rows: int = 0,
) -> Membership:
    """Assign inspected target-free rows to disjoint folds and check elapsed maturity.

    C02 verifies the outcome horizon and cutoff before passing each actual delivery
    time. Use whole UTC origins for temporal folds or whole entities for group folds.
    A row delivered exactly at the boundary minus the embargo is available.
    """
    time = spec.time_column
    temporal = spec.split.strategy == "temporal"
    if not time or not spec.entity_columns or spec.split.strategy not in ("temporal", "entity"):
        raise ValueError("expected dated rows with temporal or entity groups")
    if gap_hours < 0 or calibration_rows < 0 or (not temporal and (gap_hours or calibration_rows)):
        raise ValueError("a gap or calibration tail requires temporal partitions")
    if len({n for n, _ in maturities.values()}) != len(frame):
        raise ValueError("incomplete source row coverage")
    outer = scoring_spec(spec).model_copy(
        update={"split": spec.split.model_copy(update={"label_horizon": 0})}
    )
    split = split_dataset(frame, outer)
    stages = {"train": split.train}
    if calibration_rows:
        ordered = split.train.sort_values(time, kind="stable")
        cut = len(ordered) - calibration_rows
        if cut < 2 or ordered[time].iloc[cut - 1] == ordered[time].iloc[cut]:
            raise InvalidCalibration
        stages = {"train": ordered.iloc[:cut], "calibration": ordered.iloc[cut:]}
    stages.update(validation=split.validation, audit=split.test)
    members: list[Member] = []
    assigned: dict[str, str] = {}
    names = list(stages)
    for i, (stage, part) in enumerate(stages.items()):
        boundary = None
        if temporal and stage != "audit":
            boundary = stages[names[i + 1]][time].min().to_pydatetime()
        periods: set[datetime | str] = set()
        entities = part[list(spec.entity_columns)]
        if entities.isna().any().any() or part[time].isna().any():
            raise ValueError("missing observation time or entity")
        for key, group, origin in zip(
            keys(part, outer), entities.itertuples(index=False, name=None), part[time], strict=True
        ):
            if key not in maturities:
                raise ValueError("incomplete partition coverage")
            row, mature = maturities[key]
            observed = origin.to_pydatetime()
            if mature.tzinfo is None or mature < observed:
                raise ValueError("invalid maturity time")
            unit = row_key(group)
            late = boundary is not None and (boundary - mature) // timedelta(hours=1) < gap_hours
            if not late:
                if assigned.setdefault(unit, stage) != stage:
                    raise ValueError("entity overlap across partitions")
                periods.add(observed if temporal else unit)
            members.append(
                Member(
                    key,
                    unit,
                    observed,
                    mature,
                    row,
                    "purged" if late else stage,
                    f"{stage}_label_too_late" if late else None,
                )
            )
        if len(periods) < (2 if stage == "train" else 1):
            if calibration_rows and stage in ("train", "calibration"):
                raise InvalidCalibration
            raise ValueError("insufficient split support")
    members.sort(key=lambda m: (m.observed, m.key))
    digest = hashlib.sha256(
        f"membership/1\n{spec.digest()}\n{gap_hours}\n{calibration_rows}\n".encode()
    )
    for m in members:
        entry = row_key((m.key, m.unit, m.observed, m.mature, m.stage, m.reason))
        digest.update(entry.encode() + b"\n")
    return Membership(tuple(members), digest.hexdigest())
