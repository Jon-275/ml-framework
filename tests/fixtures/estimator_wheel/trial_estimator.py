"""A small test estimator with an independently calculable prediction."""

from importlib import import_module
from typing import Self

import numpy as np
from numpy.typing import NDArray
from sklearn.utils import RegressorTags, Tags, TargetTags

trial_settings = import_module("trial_settings")
SHIFT = 0.0


class Shift:
    """Use the training mean, a standardized feature and a configurable offset."""

    def __init__(self, offset: float = 5.0) -> None:
        self.offset = offset

    def __sklearn_tags__(self) -> Tags:
        return Tags("regressor", TargetTags(required=True), regressor_tags=RegressorTags())

    def get_params(self, deep: bool = True) -> dict[str, float]:
        return {"offset": self.offset}

    def set_params(self, **params: float) -> Self:
        if set(params) - {"offset"}:
            raise ValueError("unknown parameter")
        self.offset = params.get("offset", self.offset)
        return self

    def fit(self, X: NDArray[np.float64], y: NDArray[np.float64]) -> Self:
        self.center_ = float(y.mean())
        return self

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(
            X[:, 0] + self.center_ + self.offset + SHIFT + trial_settings.SHIFT + 0.0,
            dtype=np.float64,
        )
