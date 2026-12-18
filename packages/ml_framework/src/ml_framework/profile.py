"""Read-only exploration of the actual tabular training partition."""

import math
from typing import Any

import pandas as pd
from ml_contracts import DatasetSpec

from .data import split_dataset
from .promotion_evidence import entity_keys

_MIN_SUPPORT = 10


def _numeric(series: pd.Series, supported: bool) -> list[float] | None:
    """Summarize the middle half of supported numeric observations."""
    if not supported:
        return None
    values = [float(x) for x in series.dropna().astype(float).quantile([0.25, 0.5, 0.75])]
    return values if all(math.isfinite(x) for x in values) else None


def training_profile(frame: pd.DataFrame, spec: DatasetSpec, task: str) -> dict[str, Any]:
    """Return training-only summaries without publishing identifiers or category values."""
    if task not in ("classification", "regression", "clustering"):
        raise ValueError("choose a tabular task")
    if (task == "clustering") != (spec.target is None):
        raise ValueError("target and task disagree")
    keys = {*spec.primary_key, *spec.entity_columns}
    if spec.time_column is not None:
        keys.add(spec.time_column)
    if spec.target in keys or any(
        c.name in keys and c.availability == "after_outcome" for c in spec.columns
    ):
        raise ValueError("outcome-dependent keys cannot define profile membership")
    split = split_dataset(frame, spec)
    train = split.train
    identities = entity_keys(train, spec.entity_columns)

    def support(mask: pd.Series) -> int:
        """Count distinct declared entities with an observation, or rows if undeclared."""
        if identities is None:
            return int(mask.sum())
        return len({k for k, keep in zip(identities, mask, strict=True) if keep})

    units = len(set(identities)) if identities is not None else len(train)
    types = {c.name: c.dtype for c in spec.columns}
    blockers = []
    warnings = []
    if units < _MIN_SUPPORT:
        warnings.append("small_training_sample")
    if identities and spec.split.strategy == "random":
        seen = set(identities)
        repeated = units < len(train)
        for partition in (split.validation, split.test):
            held_out = entity_keys(partition, spec.entity_columns) or ()
            repeated = repeated or not seen.isdisjoint(held_out)
            seen.update(held_out)
        if repeated:
            warnings.append("repeated_entities_in_random_split")
    target: dict[str, Any] = {}
    if spec.target is not None:
        labels = train[spec.target]
        if labels.isna().any():
            blockers.append("missing_training_labels")
        if task == "classification":
            if not set(labels.dropna().unique()) <= {0, 1}:
                raise ValueError("binary training labels required")
            positive = labels.eq(1).fillna(False)
            negative = labels.eq(0).fillna(False)
            events = min(support(positive), support(negative))
            if events == 0:
                blockers.append("only_one_class")
            if events < _MIN_SUPPORT:
                warnings.append("low_class_support")
            target = {
                "positives": int(positive.sum()) if events >= _MIN_SUPPORT else None,
                "positive_rate": float(positive.sum() / labels.count())
                if events >= _MIN_SUPPORT
                else None,
                "minority_support": events if events >= _MIN_SUPPORT else None,
                "suppressed": events < _MIN_SUPPORT,
            }
        else:
            if types[spec.target] not in {"integer", "float"}:
                raise ValueError("numeric regression target required")
            target = {"quartiles": _numeric(labels, support(labels.notna()) >= _MIN_SUPPORT)}
    features = {}
    for name in spec.features:
        column = train[name]
        missing = int(column.isna().sum())
        distinct = int(column.nunique())
        flags = []
        key = name in (*spec.primary_key, *spec.entity_columns)
        if key:
            flags.append("identifier")
        if missing:
            flags.append("missing")
        if distinct == 0:
            flags.append("all_missing")
        elif distinct == 1:
            flags.append("constant")
        elif distinct == len(column) - missing and types[name] == "string":
            flags.append("possible_identifier")
        numeric = types[name] in {"integer", "float"}
        quartiles = _numeric(
            column, numeric and not key and support(column.notna()) >= _MIN_SUPPORT
        )
        if numeric and quartiles is None:
            flags.append("quartiles_withheld")
        features[name] = {
            "type": types[name],
            "missing": missing,
            "missing_rate": missing / len(train),
            "distinct": distinct,
            "flags": flags,
            "quartiles": quartiles,
        }
    return {
        "task": task,
        "partition": "train",
        "split_digest": split.digest,
        "rows": len(train),
        "validation": len(split.validation),
        "audit": len(split.test),
        "purged": len(frame) - len(train) - len(split.validation) - len(split.test),
        "entities": units if identities is not None else None,
        "support_floor": _MIN_SUPPORT,
        "features": features,
        "target": target,
        "warnings": warnings,
        "blockers": blockers,
        "authorized": False,
    }
