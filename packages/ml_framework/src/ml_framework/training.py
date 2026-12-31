"""Binary classification task behavior shared by every classifier adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd
from ml_contracts import ModelContract
from numpy.typing import NDArray

from . import training_steps
from .algorithms import Classifier, make_classifier, probabilities
from .data import DatasetSplit, split_dataset


@dataclass(frozen=True)
class BinaryTraining:
    model: Classifier
    baseline: Classifier
    split: DatasetSplit
    validation_score: float
    baseline_score: float


def _fit_classifier(contract: ModelContract, X: pd.DataFrame, y: NDArray[np.int64]) -> Classifier:
    """Fit the feature pipeline and classifier on the supplied training rows only."""
    model = make_classifier(contract.algorithm, contract.dataset)
    training_steps.fit_features(X, lambda rows: model.fit(rows, y))
    return model


def fit_binary(frame: pd.DataFrame, contract: ModelContract) -> BinaryTraining:
    """Fit the classifier and training prior, then compare validation average precision."""
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import average_precision_score

    if contract.algorithm.task != "classification":
        raise ValueError("binary training requires a classification contract")
    spec = contract.dataset
    if spec.target is None:
        raise ValueError("classification target is missing")
    split = split_dataset(frame, spec)
    if spec.target not in frame or frame[spec.target].isna().any():
        raise ValueError("training dataset needs complete labels")
    if not set(frame[spec.target].unique()) <= {0, 1}:
        raise ValueError("binary target must contain only integer labels 0 and 1")
    if set(split.train[spec.target].unique()) != {0, 1}:
        raise ValueError("training split requires both classes")
    if set(split.validation[spec.target].unique()) != {0, 1}:
        raise ValueError("validation split requires both classes for meaningful average precision")
    X = training_steps.features(split.train, spec)
    y = np.asarray(split.train[spec.target], dtype=np.int64)
    model = _fit_classifier(contract, X, y)
    baseline = cast(Classifier, DummyClassifier(strategy="prior"))
    baseline.fit(X, y)
    validation = training_steps.features(split.validation, spec)
    observed = np.asarray(split.validation[spec.target], dtype=np.int64)
    score = float(average_precision_score(observed, probabilities(model, validation)))
    baseline_score = float(average_precision_score(observed, probabilities(baseline, validation)))
    return BinaryTraining(model, baseline, split, score, baseline_score)


def score_binary(model: Classifier, frame: pd.DataFrame, contract: ModelContract) -> pd.DataFrame:
    """Return positive probabilities and labels in normalized key order."""
    from .algorithm_catalog import require_supported

    require_supported(contract.algorithm.algorithm_id)
    row_keys, columns = training_steps.scoring_inputs(frame, contract.dataset)
    scores = probabilities(model, columns)
    return pd.DataFrame(
        {
            "row_key": row_keys,
            "predicted_label": (scores >= 0.5).astype(np.int64),
            "probability": scores,
        }
    )
