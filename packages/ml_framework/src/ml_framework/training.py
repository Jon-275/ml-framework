"""Binary classification task behavior shared by every classifier adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd
from ml_contracts import ModelContract
from numpy.typing import NDArray

from .algorithms import Classifier, make_classifier, probabilities
from .data import DatasetSplit, keys, normalize_scoring, split_dataset
from .threads import single_threaded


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
    with single_threaded():
        model.fit(X, y)
    return model


def fit_binary(frame: pd.DataFrame, contract: ModelContract) -> BinaryTraining:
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
    X = split.train[list(spec.features)]
    y = np.asarray(split.train[spec.target], dtype=np.int64)
    model = _fit_classifier(contract, X, y)
    baseline = cast(Classifier, DummyClassifier(strategy="prior"))
    baseline.fit(X, y)
    validation = split.validation[list(spec.features)]
    observed = np.asarray(split.validation[spec.target], dtype=np.int64)
    score = float(average_precision_score(observed, probabilities(model, validation)))
    baseline_score = float(average_precision_score(observed, probabilities(baseline, validation)))
    return BinaryTraining(model, baseline, split, score, baseline_score)


def score_binary(model: Classifier, frame: pd.DataFrame, contract: ModelContract) -> pd.DataFrame:
    frame = normalize_scoring(frame, contract.dataset)
    scores = probabilities(model, frame[list(contract.dataset.features)])
    return pd.DataFrame(
        {
            "row_key": keys(frame, contract.dataset),
            "predicted_label": (scores >= 0.5).astype(np.int64),
            "probability": scores,
        }
    )
