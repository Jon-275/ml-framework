"""Shared tabular steps. Tasks own labels, estimators, evaluation and prediction checks."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import pandas as pd
from ml_contracts import DatasetSpec

from . import algorithm_catalog
from .data import keys, normalize_scoring
from .preprocessing import make_preprocessor
from .threads import single_threaded


def feature_pipeline(
    algorithm_id: str,
    task: algorithm_catalog.TabularTask,
    dataset: DatasetSpec,
    overrides: Mapping[str, Any],
) -> Any:
    """Build the unfitted catalog pipeline. Factory plugins supply their own transforms."""
    steps = [("features", make_preprocessor(dataset))]
    return algorithm_catalog.build_pipeline(algorithm_id, task, steps, overrides)


def features(rows: pd.DataFrame, dataset: DatasetSpec) -> pd.DataFrame:
    """Project an already selected partition in the contract's feature order."""
    return rows[list(dataset.features)]


def fit_features(
    columns: pd.DataFrame,
    fit: Callable[[pd.DataFrame], object],
    *additional: Callable[[pd.DataFrame], object],
) -> None:
    """Fit in place on training features only. A failed fit stops the remaining steps."""
    with single_threaded():
        for step in (fit, *additional):
            step(columns)


def scoring_inputs(frame: pd.DataFrame, dataset: DatasetSpec) -> tuple[list[str], pd.DataFrame]:
    """Derive keys and features from the same target-free, normalized rows."""
    rows = normalize_scoring(frame, dataset)
    return keys(rows, dataset), features(rows, dataset)
