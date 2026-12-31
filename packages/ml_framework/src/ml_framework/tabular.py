"""Regression and unsupervised task ports with persisted, training-only transforms."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Any, ClassVar, Literal, Protocol, cast

import numpy as np
import pandas as pd
from ml_contracts import AlgorithmSpec, Contract, DatasetSpec, ModelContract
from numpy.typing import NDArray
from pydantic import Field

from . import training_steps
from .algorithm_catalog import build_with_factory, has_factory, resolve
from .algorithms import (
    CatBoostParameters,
    EstimatorParameters,
    ForestParameters,
    LightGBMParameters,
    XGBoostParameters,
    check_implementation_version,
    contract_overrides,
)
from .data import DatasetSplit, split_dataset
from .threads import single_threaded


class Regressor(Protocol):
    def fit(self, X: pd.DataFrame, y: NDArray[np.float64]) -> object: ...
    def predict(self, X: pd.DataFrame) -> NDArray[np.float64]: ...


class Clusterer(Protocol):
    def fit(self, X: pd.DataFrame) -> object: ...
    def predict(self, X: pd.DataFrame) -> NDArray[np.int64]: ...


class ClusterPipeline(Clusterer, Protocol):
    """An sklearn ``Pipeline`` of a ``features`` step then an ``estimator`` step.

    scikit-learn ships no type information, so its steps are typed as ``Any``.
    """

    @property
    def named_steps(self) -> Mapping[str, Any]: ...


class RidgeParameters(EstimatorParameters):
    """Ridge regression parameters a contract may set."""

    alpha: Annotated[float, Field(gt=0)] | None = None
    solver: Literal["auto", "svd", "cholesky", "lsqr", "sparse_cg", "sag", "saga"] | None = None


class GradientBoostingParameters(EstimatorParameters):
    """Gradient boosting regression parameters a contract may set."""

    nullable: ClassVar[frozenset[str]] = frozenset({"max_depth"})

    n_estimators: Annotated[int, Field(ge=1, le=1000)] | None = None
    max_depth: Annotated[int, Field(ge=1)] | None = None
    learning_rate: Annotated[float, Field(gt=0)] | None = None
    random_state: int | None = None


class LinearParameters(EstimatorParameters):
    """Ordinary least squares parameters a contract may set."""

    fit_intercept: bool | None = None


class ClusterParameters(EstimatorParameters):
    """K-means parameters a contract may set."""

    n_clusters: Annotated[int, Field(ge=2, le=20)] | None = None
    n_init: Annotated[int, Field(ge=1, le=20)] | None = None
    max_iter: Annotated[int, Field(ge=1, le=500)] | None = None
    random_state: int | None = None


class MiniBatchParameters(ClusterParameters):
    """Mini-batch k-means parameters a contract may set."""

    batch_size: Annotated[int, Field(ge=8, le=4096)] | None = None


def _check(algorithm: AlgorithmSpec, task: Literal["regression", "clustering"]) -> str:
    """The canonical id of a ``task`` contract's algorithm, once its contract checks out.

    Raises:
        ValueError: The task or capabilities do not match, the id is not a
            ``task`` algorithm in the catalog, or the contract was recorded
            against another version of the algorithm's library.
    """
    expected = {"predict"} if task == "regression" else {"cluster"}
    if algorithm.task != task or set(algorithm.capabilities) != expected:
        raise ValueError("algorithm task/capabilities do not match the requested task")
    algorithm_id = resolve(algorithm.algorithm_id, task)[0].id
    check_implementation_version(algorithm, algorithm_id)
    return algorithm_id


#: The parameters a contract may set for each regressor in the algorithm catalog.
REGRESSION_PARAMETERS: dict[str, type[EstimatorParameters]] = {
    "random-forest": ForestParameters,
    "gradient-boosting": GradientBoostingParameters,
    "ridge": RidgeParameters,
    "linear-regression": LinearParameters,
    "xgboost": XGBoostParameters,
    "lightgbm": LightGBMParameters,
    "catboost": CatBoostParameters,
}
#: The parameters a contract may set for each clusterer in the algorithm catalog.
CLUSTER_PARAMETERS: dict[str, type[EstimatorParameters]] = {
    "kmeans": ClusterParameters,
    "minibatch-kmeans": MiniBatchParameters,
}


def make_regressor(algorithm: AlgorithmSpec, dataset: DatasetSpec) -> Regressor:
    """Build the regressor pipeline an ``AlgorithmSpec`` names, for any catalog regressor.

    ``algorithm_id`` is read through :mod:`ml_framework.algorithm_catalog`, so
    ``sklearn.random-forest-regressor`` (the old spelling) and ``random-forest``
    build the same estimator: the catalog's, with the contract's parameters
    over the catalog defaults.

    Raises:
        ValueError: See :func:`_check`.
        pydantic.ValidationError: Invalid ``parameters``.
    """
    algorithm_id = _check(algorithm, "regression")
    if has_factory(algorithm_id, "regression"):
        return cast(Regressor, build_with_factory(algorithm_id, "regression", algorithm, dataset))
    overrides = contract_overrides(algorithm, algorithm_id, "regression", REGRESSION_PARAMETERS)
    return cast(
        Regressor,
        training_steps.feature_pipeline(algorithm_id, "regression", dataset, overrides),
    )


def make_clusterer(algorithm: AlgorithmSpec, dataset: DatasetSpec) -> ClusterPipeline:
    """Build the clustering pipeline an ``AlgorithmSpec`` names (old spellings accepted).

    Raises:
        ValueError: See :func:`_check`.
        pydantic.ValidationError: Invalid ``parameters``.
    """
    algorithm_id = _check(algorithm, "clustering")
    if has_factory(algorithm_id, "clustering"):
        return cast(
            ClusterPipeline, build_with_factory(algorithm_id, "clustering", algorithm, dataset)
        )
    overrides = contract_overrides(algorithm, algorithm_id, "clustering", CLUSTER_PARAMETERS)
    return cast(
        ClusterPipeline,
        training_steps.feature_pipeline(algorithm_id, "clustering", dataset, overrides),
    )


def regression_values(model: Regressor, frame: pd.DataFrame) -> NDArray[np.float64]:
    with single_threaded():
        result = np.asarray(model.predict(frame), dtype=np.float64)
    if result.shape != (len(frame),) or not np.isfinite(result).all():
        raise ValueError("incomplete or nonfinite regression predictions")
    return result


def cluster_values(model: Clusterer, frame: pd.DataFrame) -> NDArray[np.int64]:
    with single_threaded():
        result = np.asarray(model.predict(frame))
    if result.shape != (len(frame),) or result.dtype.kind not in "iu" or (result < 0).any():
        raise ValueError("invalid cluster assignments")
    return np.asarray(result, dtype=np.int64)


@dataclass(frozen=True)
class RegressionTraining:
    model: Regressor
    baseline: Regressor
    split: DatasetSplit
    validation_score: float
    baseline_score: float


def fit_regression(frame: pd.DataFrame, contract: ModelContract) -> RegressionTraining:
    """Fit the regressor and training median, then compare validation mean absolute error."""
    from sklearn.dummy import DummyRegressor

    if contract.algorithm.task != "regression" or contract.dataset.target is None:
        raise ValueError("regression training requires a regression contract and target")
    spec = contract.dataset
    split = split_dataset(frame, spec)
    assert spec.target is not None
    if frame[spec.target].isna().any():
        raise ValueError("regression training requires complete targets")
    model = make_regressor(contract.algorithm, spec)
    baseline = cast(Regressor, DummyRegressor(strategy="median"))
    X = training_steps.features(split.train, spec)
    y = np.asarray(split.train[spec.target], dtype=np.float64)
    training_steps.fit_features(
        X, lambda rows: model.fit(rows, y), lambda rows: baseline.fit(rows, y)
    )
    validation = training_steps.features(split.validation, spec)
    actual = np.asarray(split.validation[spec.target], dtype=np.float64)
    return RegressionTraining(
        model,
        baseline,
        split,
        float(np.abs(actual - regression_values(model, validation)).mean()),
        float(np.abs(actual - regression_values(baseline, validation)).mean()),
    )


def score_regression(
    model: Regressor, frame: pd.DataFrame, contract: ModelContract
) -> pd.DataFrame:
    """Return predictions in normalized key order without refitting."""
    from .algorithm_catalog import require_supported

    require_supported(contract.algorithm.algorithm_id)
    row_keys, columns = training_steps.scoring_inputs(frame, contract.dataset)
    return pd.DataFrame(
        {
            "row_key": row_keys,
            "prediction": regression_values(model, columns),
        }
    )


class ClusterDiagnostics(Contract):
    training_inertia: Annotated[float, Field(ge=0)]
    training_silhouette: Annotated[float, Field(ge=-1, le=1)] | None
    silhouette_rows: Annotated[int, Field(ge=0)]
    training_cluster_sizes: dict[str, int]
    training_feature_means: dict[str, dict[str, float]]


@dataclass(frozen=True)
class ClusterTraining:
    model: Clusterer
    split: DatasetSplit
    diagnostics: ClusterDiagnostics


def fit_clustering(frame: pd.DataFrame, contract: ModelContract) -> ClusterTraining:
    """Fit a clusterer and compute diagnostics from training observations alone."""
    from sklearn.metrics import silhouette_score

    if contract.algorithm.task != "clustering" or contract.dataset.target is not None:
        raise ValueError("clustering requires an unlabeled clustering contract")
    spec = contract.dataset
    split = split_dataset(frame, spec)
    model = make_clusterer(contract.algorithm, spec)
    # A catalog clusterer is a features-then-estimator pipeline; what a
    # registered factory built may be a bare estimator, or a pipeline with
    # steps of its own names. The last step clusters; the rest transform.
    pipeline: Any = model
    is_pipeline = isinstance(getattr(pipeline, "steps", None), list) and pipeline.steps
    estimator: Any = pipeline.steps[-1][1] if is_pipeline else model
    n_clusters = getattr(estimator, "n_clusters", None)
    X = training_steps.features(split.train, spec)
    if n_clusters is not None and len(X) <= int(n_clusters):
        raise ValueError("clustering needs more training rows than clusters")
    training_steps.fit_features(X, model.fit)
    with single_threaded():
        assignments = cluster_values(model, X)
        # sklearn-specific internals remain inside this adapter/task boundary.
        if is_pipeline and len(pipeline.steps) > 1:
            transformed = pipeline[:-1].transform(X)
        else:
            transformed = X.to_numpy()
        if not hasattr(estimator, "inertia_"):
            raise ValueError(
                f"{type(estimator).__name__} reports no inertia_, which cluster diagnostics need"
            )
        silhouette = None
        sample_rows = min(1000, len(X))
        if 1 < len(set(assignments)) < len(X):
            indices = np.random.default_rng(42).choice(len(X), sample_rows, replace=False)
            sampled_labels = assignments[indices]
            if 1 < len(set(sampled_labels)) < sample_rows:
                # By position: a pandas-output pipeline transforms to a DataFrame,
                # whose [] selects columns (arrays and sparse matrices index rows).
                rows = (
                    transformed.iloc[indices]
                    if hasattr(transformed, "iloc")
                    else transformed[indices]
                )
                silhouette = float(silhouette_score(rows, sampled_labels))
        sizes = {
            str(label): int((assignments == label).sum()) for label in sorted(set(assignments))
        }
        numeric = [
            column.name
            for column in spec.columns
            if column.name in spec.features and column.dtype in ("integer", "float")
        ]
        means = {
            str(label): {
                name: float(X.loc[assignments == label, name].mean())
                for name in numeric
                if X.loc[assignments == label, name].notna().any()
            }
            for label in sorted(set(assignments))
        }
        return ClusterTraining(
            model,
            split,
            ClusterDiagnostics(
                training_inertia=float(estimator.inertia_),
                training_silhouette=silhouette,
                silhouette_rows=sample_rows if silhouette is not None else 0,
                training_cluster_sizes=sizes,
                training_feature_means=means,
            ),
        )


def score_clustering(
    model: Clusterer, frame: pd.DataFrame, contract: ModelContract
) -> pd.DataFrame:
    """Return cluster assignments in normalized key order without refitting."""
    from .algorithm_catalog import require_supported

    require_supported(contract.algorithm.algorithm_id)
    row_keys, columns = training_steps.scoring_inputs(frame, contract.dataset)
    return pd.DataFrame(
        {
            "row_key": row_keys,
            "cluster_id": cluster_values(model, columns),
        }
    )
