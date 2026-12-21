"""Fit and score a workflow model in memory, independently of persistence and policy."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from ml_contracts import DatasetSpec
from ml_contracts.development import Selection

from .algorithm_catalog import Descriptor
from .calibration_map import CalibrationMap
from .data import keys
from .preprocessing import FittedTransform, fit_fold
from .threads import single_threaded
from .training_steps import features


@dataclass(frozen=True)
class FittedBundle:
    """Fitted candidate and training prior with their shared schema and method identity."""

    descriptor: Descriptor
    transform: FittedTransform
    candidate: Any
    baseline: Any
    selection: Selection | None = None
    calibration: CalibrationMap | None = None


@dataclass(frozen=True)
class Prediction:
    """Both estimates for a single key in the scoring batch."""

    key: str
    candidate: float
    baseline: float
    raw: float | None = None


def positive_probabilities(
    classes: Sequence[int], values: object, expected: int
) -> tuple[float, ...]:
    """Select the positive label by identity after checking the full binary distribution."""
    if tuple(classes) not in ((0, 1), (1, 0)):
        raise ValueError("require both classes 0 and 1")
    probabilities = np.asarray(values, dtype=np.float64)
    if (
        probabilities.shape != (expected, 2)
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
        or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("invalid binary probabilities")
    return tuple(float(p) for p in probabilities[:, tuple(classes).index(1)])


def _batch_keys(frame: pd.DataFrame, dataset: DatasetSpec) -> list[str]:
    """Require unique keys and keep outcome columns outside fitted model operations."""
    if (
        dataset.target in frame
        or frame.empty
        or frame[list(dataset.primary_key)].isna().any().any()
    ):
        raise ValueError("expected keyed target-free rows")
    batch = keys(frame, dataset)
    if len(set(batch)) != len(batch):
        raise ValueError("duplicate model key")
    return batch


def _fit_binary(
    descriptor: Descriptor,
    train: pd.DataFrame,
    labels: Mapping[str, int],
    dataset: DatasetSpec,
    *,
    regularization: float | None = None,
) -> FittedBundle:
    """Fit each method on exactly the authorized training keys."""
    from sklearn.dummy import DummyClassifier

    batch = _batch_keys(train, dataset)
    if set(batch) != labels.keys() or any(type(y) is not int for y in labels.values()):
        raise ValueError("unmatched training outcomes")
    if set(labels.values()) != {0, 1}:
        raise ValueError("require both classes during training")
    y = np.array([labels[key] for key in batch], dtype=np.int64)
    candidate = descriptor.build()
    if regularization is not None:
        if descriptor.algorithm != "logistic-regression":
            raise ValueError("unsupported regularization")
        candidate.set_params(C=regularization)
    baseline = DummyClassifier(strategy="prior")
    columns = features(train, dataset)
    transformed = fit_fold(columns, dataset)
    matrix = transformed.transform(columns)
    with single_threaded():
        candidate.fit(matrix, y)
        baseline.fit(matrix, y)
    return FittedBundle(descriptor, transformed, candidate, baseline)


def _predict_binary(
    fitted: FittedBundle, frame: pd.DataFrame, dataset: DatasetSpec
) -> tuple[Prediction, ...]:
    """Use the frozen feature order and require one valid probability pair per key."""
    batch = _batch_keys(frame, dataset)
    matrix = fitted.transform.transform(features(frame, dataset))
    with single_threaded():
        candidate, baseline = (
            positive_probabilities(model.classes_, model.predict_proba(matrix), len(batch))
            for model in (fitted.candidate, fitted.baseline)
        )
    if fitted.calibration:
        adjusted = fitted.calibration.apply(candidate)
        return tuple(
            Prediction(k, a, b, r)
            for k, a, b, r in zip(batch, adjusted, baseline, candidate, strict=True)
        )
    return tuple(Prediction(k, c, b) for k, c, b in zip(batch, candidate, baseline, strict=True))


@dataclass(frozen=True)
class Model:
    """Bind in-memory task functions to a single reviewed estimator descriptor."""

    descriptor: Descriptor
    fit_fn: Callable[..., FittedBundle] = _fit_binary
    predict_fn: Callable[[FittedBundle, pd.DataFrame, DatasetSpec], tuple[Prediction, ...]] = (
        _predict_binary
    )

    def fit(
        self,
        train: pd.DataFrame,
        labels: Mapping[str, int],
        dataset: DatasetSpec,
        *,
        regularization: float | None = None,
    ) -> FittedBundle:
        """Fit both methods without access to holdout labels or a workspace."""
        if "predict_proba" not in self.descriptor.capabilities:
            raise ValueError("binary probability capability required")
        return self.fit_fn(self.descriptor, train, labels, dataset, regularization=regularization)

    def predict(
        self, fitted: FittedBundle, frame: pd.DataFrame, dataset: DatasetSpec
    ) -> tuple[Prediction, ...]:
        """Reject model or schema substitutions before applying the saved transform."""
        if fitted.descriptor != self.descriptor or fitted.transform.schema != dataset.digest():
            raise ValueError("model bundle does not match the scoring plan")
        return self.predict_fn(fitted, frame, dataset)
