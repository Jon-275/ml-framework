"""Read-only exploration of the actual tabular training partition."""

import math
from typing import Any

import numpy as np
import pandas as pd
from ml_contracts import DatasetSpec

from .coverage import MIN_SUPPORT, training_coverage
from .data import split_dataset
from .promotion_evidence import entity_keys


def _numeric(series: pd.Series) -> list[float] | None:
    """Summarize the middle half of supported numeric observations."""
    # Interpolation can overflow even with finite inputs. Report that failure
    # through the same withheld-summary count under any caller warning policy.
    try:
        with np.errstate(over="raise", invalid="raise"):
            values = [float(x) for x in series.dropna().astype(float).quantile([0.25, 0.5, 0.75])]
    except FloatingPointError:
        return None
    return values if all(math.isfinite(x) for x in values) else None


def training_profile(
    frame: pd.DataFrame, spec: DatasetSpec, task: str, *, group_by: str | None = None
) -> dict[str, Any]:
    """Return training summaries and coverage without identifiers or category values.

    Use group_by for one non-key string or boolean feature observed at decision time.
    An invalid selector raises ValueError. Small cells withhold the affected table.
    """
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
    unit = "entities" if identities is not None else "rows"
    withheld: dict[str, int] = {}
    guidance: dict[str, str] = {}

    def withhold(reason: str, action: str) -> None:
        """Count hidden summaries, never the small populations behind them."""
        withheld[reason] = withheld.get(reason, 0) + 1
        guidance[reason] = action

    def quartiles(column: pd.Series, identifier: bool = False) -> list[float] | None:
        """Keep identifier, small sample and calculation failures distinct."""
        if identifier:
            withhold("identifier", "Keep identifiers out of numeric summaries.")
        elif support(column.notna()) < MIN_SUPPORT:
            withhold(
                "low_numeric_support",
                f"Quartiles need observed values from at least "
                f"{MIN_SUPPORT} training {unit}. Review missing values with the owner.",
            )
        else:
            values = _numeric(column)
            if values is not None:
                return values
            withhold("nonfinite_quartiles", "Check the scale of numeric inputs with the owner.")
        return None

    types = {c.name: c.dtype for c in spec.columns}
    blockers = []
    warnings = []
    if units < MIN_SUPPORT:
        warnings.append("small_training_sample")
        guidance["small_training_sample"] = (
            f"Review training coverage with the owner. There are fewer than {MIN_SUPPORT} {unit}."
        )
    if identities and spec.split.strategy == "random":
        seen = set(identities)
        repeated = units < len(train)
        for partition in (split.validation, split.test):
            held_out = entity_keys(partition, spec.entity_columns) or ()
            repeated = repeated or not seen.isdisjoint(held_out)
            seen.update(held_out)
        if repeated:
            warnings.append("repeated_entities_in_random_split")
            guidance["repeated_entities_in_random_split"] = (
                "Review repeated entities and overlap before assessing new entities."
            )
    target: dict[str, Any] = {}
    if spec.target is not None:
        labels = train[spec.target]
        if labels.isna().any():
            blockers.append("missing_training_labels")
            guidance["missing_training_labels"] = "Resolve missing outcomes with the data owner."
        if task == "classification":
            if not set(labels.dropna().unique()) <= {0, 1}:
                raise ValueError("binary training labels required")
            positive = labels.eq(1).fillna(False)
            negative = labels.eq(0).fillna(False)
            events = min(support(positive), support(negative))
            if events == 0:
                blockers.append("only_one_class")
                guidance["only_one_class"] = "Both classes need observed training labels."
            if events < MIN_SUPPORT:
                warnings.append("low_class_support")
                withhold(
                    "low_class_support",
                    f"Class summaries need at least {MIN_SUPPORT} "
                    f"training {unit} per class. Collect mature training outcomes. "
                    "Keep validation and audit outcomes reserved.",
                )
            target = {
                "positives": int(positive.sum()) if events >= MIN_SUPPORT else None,
                "positive_rate": float(positive.sum() / labels.count())
                if events >= MIN_SUPPORT
                else None,
                "minority_support": events if events >= MIN_SUPPORT else None,
                "suppressed": events < MIN_SUPPORT,
            }
        else:
            if types[spec.target] not in {"integer", "float"}:
                raise ValueError("numeric regression target required")
            target = {"quartiles": quartiles(labels)}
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
        summary = quartiles(column, key) if numeric else None
        if numeric and summary is None:
            flags.append("quartiles_withheld")
        features[name] = {
            "type": types[name],
            "missing": missing,
            "missing_rate": missing / len(train),
            "distinct": distinct,
            "flags": flags,
            "quartiles": summary,
        }
    coverage = training_coverage(train, spec, identities, group_by=group_by)
    return {
        "coverage": {"input_rows": len(frame), **coverage},
        "task": task,
        "partition": "train",
        "split_digest": split.digest,
        "rows": len(train),
        "validation": len(split.validation),
        "audit": len(split.test),
        "purged": len(frame) - len(train) - len(split.validation) - len(split.test),
        "entities": units if identities is not None else None,
        "support_floor": MIN_SUPPORT,
        "support_unit": unit,
        "issue_counts": {
            "warnings": len(warnings),
            "blockers": len(blockers),
            "withheld": sum(withheld.values()),
        },
        "withheld_by_reason": withheld,
        "guidance": guidance,
        "features": features,
        "target": target,
        "warnings": warnings,
        "blockers": blockers,
        "authorized": False,
    }
