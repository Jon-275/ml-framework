"""Canonical numeric predictions and unlabeled cluster assignments."""

from __future__ import annotations

import hashlib
from typing import Literal

import numpy as np
import pandas as pd

from .data import row_key

TabularTask = Literal["regression", "clustering"]


def normalize_tabular(frame: pd.DataFrame, task: TabularTask) -> pd.DataFrame:
    if task not in ("regression", "clustering"):
        raise ValueError("unsupported tabular output task")
    value = "prediction" if task == "regression" else "cluster_id"
    if list(frame.columns) != ["row_key", value] or frame.empty:
        raise ValueError("invalid tabular output schema")
    result = frame.copy().sort_values("row_key").reset_index(drop=True)
    if result.isna().any().any() or result.row_key.duplicated().any():
        raise ValueError("tabular output requires unique keys and non-null values")
    if not result.row_key.map(lambda item: isinstance(item, str)).all():
        raise ValueError("tabular row keys must be strings")
    if task == "clustering":
        if (
            not result[value]
            .map(
                lambda item: (
                    isinstance(item, int | np.integer)
                    and not isinstance(item, bool | np.bool_)
                    and 0 <= item < 2**31
                )
            )
            .all()
        ):
            raise ValueError("cluster IDs must be nonnegative 32-bit integers")
        result[value] = result[value].astype("int64")
    else:
        if result[value].map(lambda item: isinstance(item, bool | np.bool_)).any():
            raise ValueError("regression predictions must be numeric")
        result[value] = result[value].astype("float64")
        if not np.isfinite(result[value]).all():
            raise ValueError("nonfinite regression prediction")
    return result


def tabular_digest(frame: pd.DataFrame, task: TabularTask) -> str:
    normalized = normalize_tabular(frame, task)
    digest = hashlib.sha256(("ml-tabular-output-v1:" + task + "\n").encode())
    for row in normalized.itertuples(index=False, name=None):
        digest.update(row_key(row).encode() + b"\n")
    return digest.hexdigest()
