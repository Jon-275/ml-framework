"""Typed classifier port and the contract factory for catalog classifiers. No database access.

:func:`make_classifier` turns a model contract's ``AlgorithmSpec`` into a
pipeline. It validates the contract's ``parameters`` and hands them to
:func:`ml_framework.algorithm_catalog.build_pipeline` as overrides of the
catalog's estimator defaults, so a contract with no parameters builds the
same estimator, with the same parameters, as the GTM builders.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Annotated, Any, ClassVar, Literal, Protocol, Self, cast

import numpy as np
import pandas as pd
from ml_contracts import AlgorithmSpec, Contract, DatasetSpec
from numpy.typing import NDArray
from pydantic import Field, model_validator

from . import algorithm_catalog, training_steps
from .threads import single_threaded

PositiveInt = Annotated[int, Field(ge=1)]
PositiveFloat = Annotated[float, Field(gt=0)]
Fraction = Annotated[float, Field(gt=0, le=1)]
NonNegativeFloat = Annotated[float, Field(ge=0)]


class Classifier(Protocol):
    """A fitted binary classifier with probabilities for the labels 0 and 1."""

    classes_: NDArray[np.int64]

    def fit(self, X: pd.DataFrame, y: NDArray[np.int64]) -> object:
        """Fit on features ``X`` and labels ``y``."""
        ...

    def predict_proba(self, X: pd.DataFrame) -> NDArray[np.float64]:
        """Class probabilities, one column per class."""
        ...


class EstimatorParameters(Contract):
    """A contract's estimator parameters: overrides of the catalog defaults.

    Every field is optional and only the names a contract gives are passed on
    (:meth:`overrides`); an omitted name keeps the catalog default
    (:func:`ml_framework.algorithm_catalog.defaults`). An explicit ``null`` is
    refused except for the names in :attr:`nullable`, where it has a meaning
    (``max_depth: null`` is no depth limit).
    """

    nullable: ClassVar[frozenset[str]] = frozenset()

    @model_validator(mode="after")
    def _null_only_where_meaningful(self) -> Self:
        """Refuse ``null`` for a parameter whose ``null`` means nothing."""
        for name in sorted(self.model_fields_set):
            if getattr(self, name) is None and name not in self.nullable:
                raise ValueError(f"{name} must not be null")
        return self

    def overrides(self) -> dict[str, Any]:
        """The parameters the contract gave, as estimator keyword arguments."""
        return self.model_dump(exclude_unset=True, exclude={"schema_version"})


class GaussianParameters(EstimatorParameters):
    """Dense classifier drill, used only with its explicit descriptor."""

    var_smoothing: PositiveFloat | None = None


GAUSSIAN = algorithm_catalog.Algorithm(
    id="gaussian-nb",
    library="scikit-learn",
    module="sklearn",
    distributions=("scikit-learn",),
    estimators={"classification": "sklearn.naive_bayes:GaussianNB"},
    aliases={"sklearn.gaussian-nb": "classification"},
    summary="Gaussian naive Bayes for dense numeric features",
    search_spaces={"classification": algorithm_catalog.NotTuned("Explicit smoothing only.")},
    defaults={"classification": {"var_smoothing": 1e-9}},
)


class LogisticParameters(EstimatorParameters):
    """Logistic regression parameters a contract may set."""

    C: PositiveFloat | None = None
    max_iter: Annotated[int, Field(ge=1, le=10000)] | None = None
    random_state: int | None = None


class ForestParameters(EstimatorParameters):
    """Random forest parameters a contract may set (classifier and regressor)."""

    nullable: ClassVar[frozenset[str]] = frozenset({"max_depth"})

    n_estimators: Annotated[int, Field(ge=1, le=500)] | None = None
    max_depth: PositiveInt | None = None
    min_samples_leaf: PositiveInt | None = None
    random_state: int | None = None
    n_jobs: Literal[1] | None = None


class XGBoostParameters(EstimatorParameters):
    """XGBoost parameters a contract may set (the catalog search space's, and sizes).

    Every setting the earlier ``model_registry`` factory accepted is accepted
    unchanged, so a contract written for it still builds: ``max_depth`` 0
    (XGBoost's "no limit") and any ``n_jobs`` (the catalog default is 1, for
    reproducible runs).
    """

    nullable: ClassVar[frozenset[str]] = frozenset({"max_depth"})

    n_estimators: PositiveInt | None = None
    max_depth: Annotated[int, Field(ge=0)] | None = None
    learning_rate: PositiveFloat | None = None
    subsample: Fraction | None = None
    colsample_bytree: Fraction | None = None
    min_child_weight: NonNegativeFloat | None = None
    reg_alpha: NonNegativeFloat | None = None
    reg_lambda: NonNegativeFloat | None = None
    random_state: int | None = None
    n_jobs: int | None = None


class LightGBMParameters(EstimatorParameters):
    """LightGBM parameters a contract may set (the catalog search space's, and sizes).

    Every setting the earlier ``model_registry`` factory accepted is accepted
    unchanged: ``max_depth`` -1 (any value up to 0 is LightGBM's "no limit"),
    ``verbose`` and any ``n_jobs`` (the catalog default is 1).
    """

    nullable: ClassVar[frozenset[str]] = frozenset({"max_depth"})

    n_estimators: PositiveInt | None = None
    max_depth: int | None = None
    learning_rate: PositiveFloat | None = None
    num_leaves: Annotated[int, Field(ge=2)] | None = None
    colsample_bytree: Fraction | None = None
    min_child_samples: PositiveInt | None = None
    reg_alpha: NonNegativeFloat | None = None
    reg_lambda: NonNegativeFloat | None = None
    random_state: int | None = None
    n_jobs: int | None = None
    verbose: int | None = None


class CatBoostParameters(EstimatorParameters):
    """CatBoost parameters a contract may set, under CatBoost's or scikit-learn's names.

    ``n_estimators`` and ``max_depth`` are read as ``iterations`` and
    ``depth``; giving both spellings of one is refused when the model is built.
    Every setting the earlier ``model_registry`` factory accepted is accepted
    unchanged: ``learning_rate: null`` (CatBoost chooses it) and any
    ``thread_count`` (the catalog default is 1).
    """

    nullable: ClassVar[frozenset[str]] = frozenset({"depth", "max_depth", "learning_rate"})

    iterations: PositiveInt | None = None
    n_estimators: PositiveInt | None = None
    depth: PositiveInt | None = None
    max_depth: PositiveInt | None = None
    learning_rate: PositiveFloat | None = None
    l2_leaf_reg: PositiveFloat | None = None
    random_seed: int | None = None
    thread_count: int | None = None


#: The parameters a contract may set for each classifier in the catalog.
CLASSIFIER_PARAMETERS: dict[str, type[EstimatorParameters]] = {
    "random-forest": ForestParameters,
    "logistic-regression": LogisticParameters,
    "xgboost": XGBoostParameters,
    "lightgbm": LightGBMParameters,
    "catboost": CatBoostParameters,
}


#: The parameters the contract factory used, before the catalog declared its
#: defaults, wherever they differ from the catalog's. A historic record, not a
#: second set of defaults: the contracts that published results with them (the
#: committed ``models/`` contracts, the ``ml-delivery`` demo and public-demo
#: contracts, ``gtm_domain``'s evidence models) write these out explicitly, so
#: their results stay reproducible. A new contract leaves them out and gets the
#: catalog defaults.
PUBLISHED_PARAMETERS: dict[tuple[str, str], dict[str, Any]] = {
    ("random-forest", "classification"): {
        "n_estimators": 60,
        "max_depth": 8,
        "min_samples_leaf": 2,
        "random_state": 42,
        "n_jobs": 1,
    },
    ("random-forest", "regression"): {
        "n_estimators": 60,
        "max_depth": 8,
        "min_samples_leaf": 2,
        "random_state": 42,
        "n_jobs": 1,
    },
    ("logistic-regression", "classification"): {"C": 1.0, "max_iter": 300, "random_state": 42},
    ("ridge", "regression"): {"alpha": 1.0, "solver": "lsqr"},
}


def published_parameters(algorithm_id: str, task: str) -> dict[str, Any]:
    """A copy of the parameters published contracts write for ``algorithm_id`` and ``task``.

    Empty when the catalog defaults are what the contract factory always
    built (gradient boosting, linear regression, k-means).

    Raises:
        ValueError: ``algorithm_id`` is not an id or old spelling for ``task``.
    """
    algorithm, resolved = algorithm_catalog.resolve(algorithm_id, task)
    if algorithm is GAUSSIAN:
        return dict(GAUSSIAN.defaults[resolved])
    return dict(PUBLISHED_PARAMETERS.get((algorithm.id, resolved), {}))


def check_implementation_version(algorithm: AlgorithmSpec, algorithm_id: str) -> None:
    """Refuse a contract recorded against another version of the algorithm's library.

    Raises:
        ValueError: ``implementation_version`` is not the installed version of
            the library behind ``algorithm_id``.
    """
    installed = algorithm_catalog.library_version(algorithm_id)
    if algorithm.implementation_version != installed:
        raise ValueError(
            f"algorithm implementation version {algorithm.implementation_version} does not"
            f" match the installed {algorithm_catalog.get(algorithm_id).library} {installed}"
        )


def contract_overrides(
    algorithm: AlgorithmSpec,
    algorithm_id: str,
    task: str,
    contracts: Mapping[str, type[EstimatorParameters]],
) -> dict[str, Any]:
    """The contract's ``parameters``, validated, as estimator overrides.

    A built-in id is validated by its parameter contract in ``contracts``
    (names, ranges, ``null``). An id registered at runtime
    (:func:`ml_framework.algorithm_catalog.register`) has none, so its names
    are checked against the estimator's constructor arguments (any name, when
    the constructor takes ``**kwargs``).

    Raises:
        pydantic.ValidationError: An unknown name, a value out of range, or a
            ``null`` that means nothing (a built-in id).
        ValueError: A name the registered estimator does not take.
    """
    contract = contracts.get(algorithm_id)
    if contract is not None:
        return contract.model_validate_json(json.dumps(algorithm.parameters)).overrides()
    accepted = algorithm_catalog.parameter_names(algorithm_id, task)
    if accepted is not None:  # the constructor does not take **kwargs
        unknown = sorted(set(algorithm.parameters) - accepted)
        if unknown:
            raise ValueError(f"{algorithm_id} {task} takes no parameter {unknown[0]!r}")
    return algorithm.fit_copy().parameters


def make_classifier(algorithm: AlgorithmSpec, dataset: DatasetSpec) -> Classifier:
    """Build the classifier pipeline an ``AlgorithmSpec`` names, for any catalog classifier.

    ``algorithm_id`` is read through :mod:`ml_framework.algorithm_catalog`, so a
    contract written with an old spelling (``sklearn.random-forest``,
    ``xgboost.xgb-classifier``) builds the same estimator as the canonical id.
    The pipeline is the dataset's preprocessor then the catalog estimator,
    with the contract's parameters over the catalog defaults.

    Raises:
        ValueError: Not a binary probability classifier, an id that is not a
            catalog classifier, or a contract recorded against another
            version of the algorithm's library.
        pydantic.ValidationError: Invalid ``parameters``.
        TypeError: A registered factory returned something that is not a
            probability classifier.
    """
    if algorithm.task != "classification" or set(algorithm.capabilities) != {
        "predict",
        "predict_proba",
    }:
        raise ValueError("this adapter requires binary classification and probability capability")
    algorithm_id = algorithm_catalog.resolve(algorithm.algorithm_id, "classification")[0].id
    check_implementation_version(algorithm, algorithm_id)
    if algorithm_catalog.has_factory(algorithm_id, "classification"):
        # A plug-in registered with a factory: the catalog calls it and checks the result.
        return cast(
            Classifier,
            algorithm_catalog.build_with_factory(
                algorithm_id, "classification", algorithm, dataset
            ),
        )
    contracts = CLASSIFIER_PARAMETERS
    if algorithm_catalog.get(algorithm_id) is GAUSSIAN:
        if any(item.dtype not in {"float", "integer"} for item in dataset.feature_specs()):
            raise ValueError("GaussianNB requires dense numeric inputs.")
        contracts = {algorithm_id: GaussianParameters}
    overrides = contract_overrides(algorithm, algorithm_id, "classification", contracts)
    return cast(
        Classifier,
        training_steps.feature_pipeline(algorithm_id, "classification", dataset, overrides),
    )


def probabilities(model: Classifier, frame: pd.DataFrame) -> NDArray[np.float64]:
    """The positive-class probability for each row of ``frame``, checked.

    Raises:
        ValueError: Labels other than 0 and 1, or missing, nonfinite or
            invalid probabilities.
    """
    if tuple(model.classes_) != (0, 1):
        raise ValueError("classifier labels must be binary integers 0 and 1")
    with single_threaded():
        result = np.asarray(model.predict_proba(frame), dtype=np.float64)
    if result.shape != (len(frame), 2) or not np.isfinite(result).all():
        raise ValueError("incomplete or nonfinite probability output")
    if (result < 0).any() or (result > 1).any() or not np.allclose(result.sum(axis=1), 1):
        raise ValueError("invalid probability output")
    return result[:, 1]
