"""The one catalog of algorithms: canonical ids, old spellings and estimators.

Every factory that turns an algorithm name into an estimator or a forecaster
reads this table: the contract factories in :mod:`ml_framework`
(``AlgorithmSpec.algorithm_id``), the forecast adapter
(:func:`ml_framework.forecast_models.make_forecaster`), the GTM model
factories in ``gtm_models`` and the ``ml-delivery`` demos. An id means one
estimator class per task everywhere.

Ids are lower-case words joined by hyphens (``random-forest``, ``autoets``).
The task (classification, regression, clustering or forecasting) is not part
of the id: a contract carries it in ``AlgorithmSpec.task`` and each GTM
factory knows its own.

Earlier releases wrote other spellings (``random_forest``,
``sklearn.random-forest-regressor``, ``xgboost.xgb-classifier``, and for
forecasters ``statsforecast.autoets``, ``native.seasonal-naive``,
``mlforecast.random-forest`` and ``prophet.prophet``), and those are kept in
model contracts, model registries and run records. They are aliases:
:func:`resolve` and :func:`canonical_id` map them to the canonical id when a
name is read, and only canonical ids are written. A spelling that named a task
(``...-regressor``, or any dotted forecasting id) only resolves for that task.

Each entry also declares, once per task, whether it is tuned
(:func:`tuning`). A tuned entry has a hyperparameter search space
(:func:`search_space`): Optuna, FLAML, grid and random search all render that
one :class:`SearchSpace`, under the parameter names of the pipeline that is
deployed. Every pipeline built from this catalog ends in an ``estimator``
step, so a space's names are ``estimator__<constructor argument>``
(``estimator__max_depth``) and ``pipeline.set_params(**config)`` applies a
tuned configuration to the deployed pipeline unchanged. An entry no tuner
searches declares :class:`NotTuned` with the reason instead, and
:func:`search_space` refuses it (:class:`NotTunedError`) rather than invent a
space. Every forecaster is such an entry today.

Each entry also declares, once per task, its estimator defaults (the
constructor arguments every model built for that id starts from), and this
module is the only place a catalog estimator is constructed:
:func:`build_estimator` returns the estimator and :func:`build_pipeline` the
pipeline that ends in it. The contract factories in :mod:`ml_framework`
(``make_classifier``, ``make_regressor``, ``make_clusterer``), the GTM builders
in ``gtm_models.algorithm_catalog`` and the ``ml-delivery`` scheduler all build
through them, so an id with no explicit parameters is the same estimator,
with the same parameters, everywhere. A caller's parameters override the
defaults; scikit-learn's size names (``n_estimators``, ``max_depth``) are
translated for CatBoost, and ``max_depth=None`` means each library's own
"no limit" (or its own default depth, for XGBoost and CatBoost).

Importing this module imports no estimator or tuning library:
:func:`estimator_class` imports the estimator it is asked for, and
:meth:`SearchSpace.flaml` imports FLAML's domains only when it is called.

Run ``python -m ml_framework.algorithm_catalog`` to print the Markdown tables
published in the docs.
"""

from __future__ import annotations

import copy
import dis
import enum
import functools
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import itertools
import json
import math
import random
import re
import sys
import threading
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

TabularTask = Literal["classification", "regression", "clustering"]
#: Every task an algorithm in this catalog can have.
Task = Literal["classification", "regression", "clustering", "forecasting"]
TABULAR_TASKS: tuple[TabularTask, ...] = ("classification", "regression", "clustering")
TASKS: tuple[Task, ...] = (*TABULAR_TASKS, "forecasting")

#: The name of the last step of every pipeline built from this catalog.
ESTIMATOR_STEP = "estimator"
#: The prefix that turns an estimator argument into the pipeline's parameter name.
PIPELINE_PREFIX = ESTIMATOR_STEP + "__"

#: A value a categorical hyperparameter can take (what Optuna accepts, minus None).
ChoiceValue = str | int | float | bool


class ParamSuggester(Protocol):
    """The part of ``optuna.Trial`` that :meth:`SearchSpace.suggest` uses."""

    def suggest_int(
        self, name: str, low: int, high: int, *, step: int = 1, log: bool = False
    ) -> int:
        """An integer in ``[low, high]``."""
        ...

    def suggest_float(
        self, name: str, low: float, high: float, *, step: float | None = None, log: bool = False
    ) -> float:
        """A float in ``[low, high]``."""
        ...

    def suggest_categorical(self, name: str, choices: Sequence[ChoiceValue]) -> object:
        """One of ``choices``."""
        ...


def _check_range(name: str, low: float, high: float, default: float, log: bool) -> None:
    """Refuse an empty range, a default outside it, or a log scale that reaches 0."""
    if not low < high:
        raise ValueError(f"{name}: low {low} must be below high {high}")
    if not low <= default <= high:
        raise ValueError(f"{name}: default {default} is outside [{low}, {high}]")
    if log and low <= 0:
        raise ValueError(f"{name}: a log scale needs low > 0, not {low}")


@dataclass(frozen=True)
class IntParam:
    """An integer hyperparameter searched in ``[low, high]`` (both inclusive).

    Attributes:
        name: The estimator's constructor argument.
        low: The smallest value searched.
        high: The largest value searched.
        default: Where a search starts (FLAML's ``init_value``, AutoML's baseline).
        log: Search on a log scale.
    """

    name: str
    low: int
    high: int
    default: int
    log: bool = False

    def __post_init__(self) -> None:
        """Validate the range."""
        _check_range(self.name, self.low, self.high, self.default, self.log)


@dataclass(frozen=True)
class FloatParam:
    """A real hyperparameter searched in ``[low, high]``.

    Attributes:
        name: The estimator's constructor argument.
        low: The smallest value searched.
        high: The largest value searched.
        default: Where a search starts.
        log: Search on a log scale.
    """

    name: str
    low: float
    high: float
    default: float
    log: bool = False

    def __post_init__(self) -> None:
        """Validate the range."""
        _check_range(self.name, self.low, self.high, self.default, self.log)


@dataclass(frozen=True)
class ChoiceParam:
    """A categorical hyperparameter; the first option is the default.

    A single option keeps the parameter fixed: it is in every configuration
    but nothing is searched.

    Attributes:
        name: The estimator's constructor argument.
        options: The distinct values searched, default first.
    """

    name: str
    options: tuple[ChoiceValue, ...]

    def __post_init__(self) -> None:
        """Validate the options."""
        if not self.options or len({repr(o) for o in self.options}) != len(self.options):
            raise ValueError(f"{self.name}: needs one or more distinct options")

    @property
    def default(self) -> ChoiceValue:
        """Where a search starts."""
        return self.options[0]


HyperParam = IntParam | FloatParam | ChoiceParam


def _axis(param: IntParam | FloatParam, points: int) -> list[float]:
    """``points`` values from ``low`` to ``high``, evenly spaced on the parameter's scale."""
    if points < 2:
        raise ValueError(f"a grid needs at least 2 points per range, not {points}")
    if param.log:
        lo, hi = math.log(param.low), math.log(param.high)
        values = [math.exp(lo + (hi - lo) * i / (points - 1)) for i in range(points)]
    else:
        values = [param.low + (param.high - param.low) * i / (points - 1) for i in range(points)]
    # Exact endpoints, whatever the floating-point round trip did.
    values[0], values[-1] = float(param.low), float(param.high)
    return values


def _draw(param: HyperParam, rng: random.Random) -> ChoiceValue:
    """One value of ``param``, drawn uniformly on its scale."""
    if isinstance(param, ChoiceParam):
        return rng.choice(param.options)
    if param.log:
        value = math.exp(rng.uniform(math.log(param.low), math.log(param.high)))
    else:
        value = rng.uniform(param.low, param.high)
    if isinstance(param, IntParam):
        return min(param.high, max(param.low, round(value)))
    return min(param.high, max(param.low, value))


@dataclass(frozen=True)
class SearchSpace:
    """One hyperparameter search space, rendered for every tuner.

    :func:`search_space` returns the catalog's spaces with ``prefix`` set to
    :data:`PIPELINE_PREFIX`, so every name a renderer emits is a parameter of
    the deployed pipeline. A space for your own ``train_fn``
    (:meth:`from_choices`) usually has no prefix.

    Attributes:
        params: The hyperparameters, in search order.
        prefix: Put before each parameter's name in everything rendered.
    """

    params: tuple[HyperParam, ...]
    prefix: str = ""

    def __post_init__(self) -> None:
        """Refuse an empty space or a name used twice."""
        names = [p.name for p in self.params]
        if not names:
            raise ValueError("a search space needs at least one parameter")
        if len(names) != len(set(names)):
            raise ValueError(f"a search space names a parameter twice: {names}")

    @classmethod
    def from_choices(
        cls, choices: Mapping[str, Sequence[ChoiceValue]], prefix: str = ""
    ) -> SearchSpace:
        """A space of categorical parameters, one per name (a plain grid)."""
        return cls(tuple(ChoiceParam(n, tuple(v)) for n, v in choices.items()), prefix)

    def names(self) -> tuple[str, ...]:
        """The parameter names every renderer emits (prefixed)."""
        return tuple(self.prefix + p.name for p in self.params)

    def defaults(self) -> dict[str, object]:
        """The starting configuration: each parameter at its default."""
        return {self.prefix + p.name: p.default for p in self.params}

    def suggest(self, trial: ParamSuggester) -> dict[str, object]:
        """One configuration suggested by an Optuna ``trial``."""
        config: dict[str, object] = {}
        for p in self.params:
            name = self.prefix + p.name
            if isinstance(p, IntParam):
                config[name] = trial.suggest_int(name, p.low, p.high, log=p.log)
            elif isinstance(p, FloatParam):
                config[name] = trial.suggest_float(name, p.low, p.high, log=p.log)
            else:
                config[name] = trial.suggest_categorical(name, list(p.options))
        return config

    def flaml(self) -> dict[str, dict[str, Any]]:
        """The space as a FLAML learner ``search_space`` (``domain`` and ``init_value``).

        FLAML's integer domains exclude their upper bound, so ``high + 1`` is
        passed to search ``[low, high]``.
        """
        # FLAML ships no type information; its domains are opaque objects.
        tune: Any = importlib.import_module("flaml.tune")
        rendered: dict[str, dict[str, Any]] = {}
        for p in self.params:
            if isinstance(p, IntParam):
                domain = (tune.lograndint if p.log else tune.randint)(p.low, p.high + 1)
            elif isinstance(p, FloatParam):
                domain = (tune.loguniform if p.log else tune.uniform)(p.low, p.high)
            else:
                domain = tune.choice(list(p.options))
            rendered[self.prefix + p.name] = {"domain": domain, "init_value": p.default}
        return rendered

    def grid_values(self, points: int = 3) -> dict[str, list[ChoiceValue]]:
        """The values grid search tries for each parameter.

        A range gets ``points`` values from ``low`` to ``high`` (both included),
        evenly spaced on its scale; integers are rounded and deduplicated. A
        categorical parameter gets every option.
        """
        grid: dict[str, list[ChoiceValue]] = {}
        for p in self.params:
            name = self.prefix + p.name
            if isinstance(p, ChoiceParam):
                grid[name] = list(p.options)
            elif isinstance(p, IntParam):
                grid[name] = list(dict.fromkeys(round(v) for v in _axis(p, points)))
            else:
                grid[name] = list(_axis(p, points))
        return grid

    def grid(self, points: int = 3) -> list[dict[str, object]]:
        """Every combination of :meth:`grid_values`: the configurations grid search runs."""
        values = self.grid_values(points)
        keys = list(values)
        return [
            dict(zip(keys, combo, strict=True)) for combo in itertools.product(*values.values())
        ]

    def random(self, n_trials: int = 20, seed: int | None = None) -> list[dict[str, object]]:
        """Up to ``n_trials`` distinct configurations drawn within the bounds (seeded)."""
        rng = random.Random(seed)
        seen: set[tuple[tuple[str, str], ...]] = set()
        configs: list[dict[str, object]] = []
        for _ in range(n_trials):
            config: dict[str, object] = {self.prefix + p.name: _draw(p, rng) for p in self.params}
            key = tuple(sorted((k, repr(v)) for k, v in config.items()))
            if key not in seen:
                seen.add(key)
                configs.append(config)
        return configs

    def describe(self) -> str:
        """The parameters as Markdown, for the docs table."""
        parts = []
        for p in self.params:
            if isinstance(p, ChoiceParam):
                parts.append(f"`{p.name}` one of {', '.join(map(repr, p.options))}")
            else:
                scale = ", log" if p.log else ""
                parts.append(f"`{p.name}` {p.low}..{p.high}{scale}")
        return "; ".join(parts)


@dataclass(frozen=True)
class NotTuned:
    """The declaration that no tuner searches an algorithm for a task.

    Attributes:
        reason: Why nothing is searched (shown in the docs and in errors).
    """

    reason: str

    def __post_init__(self) -> None:
        """Refuse a declaration without a reason."""
        if not self.reason.strip():
            raise ValueError("a NotTuned declaration needs a reason")


class NotTunedError(ValueError):
    """Raised when a search space is asked for an algorithm that is not tuned."""


#: What an entry declares for each task: the hyperparameters searched, or why none are.
Tuning = tuple[HyperParam, ...] | NotTuned


@dataclass(frozen=True, eq=False)
class Algorithm:
    """One algorithm: its canonical id, the library behind it and its estimators.

    Attributes:
        id: The canonical id, the only spelling that is written.
        library: The library's display name.
        module: The Python module to import to use the library.
        distributions: Installed distributions that provide ``module`` (the
            first one found gives the version recorded with a model).
        estimators: ``"module:Class"`` of the estimator for each task, in the
            order of preference (the first task is the default).
        aliases: Old spellings, each with the task it implies (``None`` when
            the spelling did not name a task).
        summary: A short description for the docs.
        search_spaces: What is tuned for each task (one entry per task in
            ``estimators``): the hyperparameters, named as the estimator's
            constructor arguments, or :class:`NotTuned` with the reason
            nothing is searched. Class weighting is not among them: it is a
            build argument, because it can change the estimator class.
        defaults: The estimator's constructor arguments for each task, the
            one place they are declared (:func:`build_estimator`). Every
            tabular task declares them (possibly none: the library's own
            defaults), unless a factory builds it. A forecasting task without
            an entry is built by
            :func:`ml_framework.forecast_models.make_forecaster` from the
            versioned parameters its contract carries.
        factories: For an entry registered at runtime with the deprecated
            ``factory=`` (:mod:`ml_framework.model_registry`), the callable
            that builds its model from ``(AlgorithmSpec, DatasetSpec)``, per
            task. The catalog calls it (:func:`build_with_factory`) and checks
            what it returns; ``estimators`` then names the factory itself.
    """

    id: str
    library: str
    module: str
    distributions: tuple[str, ...]
    estimators: Mapping[Task, str]
    summary: str
    search_spaces: Mapping[Task, Tuning]
    aliases: Mapping[str, Task | None] = field(default_factory=dict)
    defaults: Mapping[Task, Mapping[str, Any]] = field(default_factory=dict)
    factories: Mapping[Task, Callable[[Any, Any], Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Every task declares its tuning; every tabular task its defaults or factory."""
        if set(self.search_spaces) != set(self.estimators):
            raise ValueError(
                f"{self.id}: search spaces must cover exactly {tuple(self.estimators)}"
            )
        if not set(self.defaults) <= set(self.estimators):
            raise ValueError(f"{self.id}: defaults declared for a task it has no estimator for")
        if not set(self.factories) <= set(self.estimators):
            raise ValueError(f"{self.id}: a factory declared for a task it has no estimator for")
        missing = [
            t
            for t in self.estimators
            if t in TABULAR_TASKS and t not in self.defaults and t not in self.factories
        ]
        if missing:
            raise ValueError(f"{self.id}: no estimator defaults declared for {missing}")

    @property
    def tasks(self) -> tuple[Task, ...]:
        """The tasks this algorithm has an estimator for (the default first)."""
        return tuple(self.estimators)


_SKLEARN = ("scikit-learn",)

# Search spaces. Each is declared once here and rendered for Optuna, FLAML,
# grid and random search by SearchSpace. A space's defaults are where a tuner
# starts; they match the estimator defaults below (100 trees of depth 6) or the
# library's own.
_TREES = IntParam("n_estimators", 50, 300, default=100)
_LEARNING_RATE = FloatParam("learning_rate", 0.01, 0.3, default=0.1, log=True)
_COLSAMPLE = FloatParam("colsample_bytree", 0.6, 1.0, default=1.0)
_REG_ALPHA = FloatParam("reg_alpha", 1e-8, 10.0, default=1e-8, log=True)
_REG_LAMBDA = FloatParam("reg_lambda", 1e-8, 10.0, default=1.0, log=True)
_FOREST: tuple[HyperParam, ...] = (
    _TREES,
    IntParam("max_depth", 3, 15, default=6),
    IntParam("min_samples_split", 2, 20, default=2),
    IntParam("min_samples_leaf", 1, 10, default=1),
    ChoiceParam("max_features", ("sqrt", "log2", 1.0)),
)
_XGBOOST: tuple[HyperParam, ...] = (
    _TREES,
    IntParam("max_depth", 3, 10, default=6),
    _LEARNING_RATE,
    FloatParam("subsample", 0.6, 1.0, default=1.0),
    _COLSAMPLE,
    IntParam("min_child_weight", 1, 10, default=1),
    _REG_ALPHA,
    _REG_LAMBDA,
)
# LightGBM ignores `subsample` unless bagging is switched on (`subsample_freq`),
# so it is not searched.
_LIGHTGBM: tuple[HyperParam, ...] = (
    _TREES,
    IntParam("max_depth", 3, 10, default=6),
    _LEARNING_RATE,
    IntParam("num_leaves", 15, 100, default=31),
    _COLSAMPLE,
    IntParam("min_child_samples", 5, 50, default=20),
    _REG_ALPHA,
    _REG_LAMBDA,
)
# CatBoost's own names: it refuses n_estimators/max_depth next to them.
_CATBOOST: tuple[HyperParam, ...] = (
    IntParam("iterations", 50, 300, default=100),
    IntParam("depth", 3, 10, default=6),
    _LEARNING_RATE,
    FloatParam("l2_leaf_reg", 1.0, 10.0, default=3.0, log=True),
)
_KMEANS = IntParam("n_clusters", 2, 12, default=8)

# Estimator defaults. These are the constructor arguments the deployed GTM
# models were built with before this table existed (gtm_models' builders), so
# GTM models are unchanged; the ml-framework contract factories, which used to
# keep their own smaller forests (60 trees of depth 8, min leaf 2), now build
# the same estimators (see the CHANGELOG). Each run is seeded and uses one
# thread, so a model is reproducible.
_SEED = 42
_FOREST_CLASSIFIER: Mapping[str, Any] = {
    "n_estimators": 100,
    "max_depth": 6,
    "random_state": _SEED,
    "n_jobs": 1,
}
# max_depth None: each tree grows until its leaves are pure (scikit-learn's default).
_FOREST_REGRESSOR: Mapping[str, Any] = {"n_estimators": 100, "random_state": _SEED, "n_jobs": 1}
_XGBOOST_QUIET: Mapping[str, Any] = {"random_state": _SEED, "n_jobs": 1, "verbosity": 0}
_LIGHTGBM_QUIET: Mapping[str, Any] = {"random_state": _SEED, "n_jobs": 1, "verbose": -1}
_CATBOOST_QUIET: Mapping[str, Any] = {
    "random_seed": _SEED,
    "thread_count": 1,
    "verbose": False,
    "allow_writing_files": False,  # no catboost_info/ in the working directory
}
_KMEANS_DEFAULTS: Mapping[str, Any] = {
    "n_clusters": 3,
    "n_init": 10,
    "max_iter": 100,
    "random_state": _SEED,
}

# Forecasters. Each is fitted per rolling origin with the fixed, versioned
# parameters its contract carries (ml_framework.forecast_models); backtests
# compare algorithms against a baseline, never configurations of one, so no
# forecaster has a search space. Each says so here rather than by omission.
_ML_FRAMEWORK = ("ml-framework",)
_SEASONAL_FORECASTER = "ml_framework.forecast_models:SeasonalForecaster"

ALGORITHMS: tuple[Algorithm, ...] = (
    Algorithm(
        id="random-forest",
        library="scikit-learn",
        module="sklearn",
        distributions=_SKLEARN,
        estimators={
            "classification": "sklearn.ensemble:RandomForestClassifier",
            "regression": "sklearn.ensemble:RandomForestRegressor",
        },
        summary="Bagged decision trees",
        search_spaces={"classification": _FOREST, "regression": _FOREST},
        aliases={
            "random_forest": None,
            "sklearn.random-forest": "classification",
            "sklearn.random-forest-regressor": "regression",
            "random-forest-regressor": "regression",
        },
        defaults={"classification": _FOREST_CLASSIFIER, "regression": _FOREST_REGRESSOR},
    ),
    Algorithm(
        id="logistic-regression",
        library="scikit-learn",
        module="sklearn",
        distributions=_SKLEARN,
        estimators={"classification": "sklearn.linear_model:LogisticRegression"},
        summary="Linear model of the log-odds",
        search_spaces={"classification": (FloatParam("C", 1e-3, 100.0, default=1.0, log=True),)},
        aliases={"logistic_regression": None, "sklearn.logistic-regression": "classification"},
        defaults={"classification": {"max_iter": 1000, "random_state": _SEED}},
    ),
    Algorithm(
        id="gradient-boosting",
        library="scikit-learn",
        module="sklearn",
        distributions=_SKLEARN,
        estimators={"regression": "sklearn.ensemble:GradientBoostingRegressor"},
        summary="Boosted decision trees (scikit-learn)",
        search_spaces={
            "regression": (
                _TREES,
                IntParam("max_depth", 2, 8, default=3),
                _LEARNING_RATE,
                FloatParam("subsample", 0.6, 1.0, default=1.0),
            )
        },
        aliases={"gradient_boosting": None},
        defaults={"regression": {"n_estimators": 100, "random_state": _SEED}},
    ),
    Algorithm(
        id="ridge",
        library="scikit-learn",
        module="sklearn",
        distributions=_SKLEARN,
        estimators={"regression": "sklearn.linear_model:Ridge"},
        summary="Linear regression with an L2 penalty",
        search_spaces={"regression": (FloatParam("alpha", 1e-3, 100.0, default=1.0, log=True),)},
        aliases={"sklearn.ridge": "regression"},
        defaults={"regression": {"alpha": 1.0}},
    ),
    Algorithm(
        id="linear-regression",
        library="scikit-learn",
        module="sklearn",
        distributions=_SKLEARN,
        estimators={"regression": "sklearn.linear_model:LinearRegression"},
        summary="Ordinary least squares",
        search_spaces={"regression": (ChoiceParam("fit_intercept", (True, False)),)},
        aliases={"linear": None, "linear_regression": None},
        defaults={"regression": {}},
    ),
    Algorithm(
        id="xgboost",
        library="XGBoost",
        module="xgboost",
        # Installed as xgboost-cpu on Linux and Windows; both provide `xgboost`.
        distributions=("xgboost", "xgboost-cpu"),
        estimators={
            "classification": "xgboost:XGBClassifier",
            "regression": "xgboost:XGBRegressor",
        },
        summary="Gradient-boosted trees (XGBoost)",
        search_spaces={"classification": _XGBOOST, "regression": _XGBOOST},
        aliases={
            "xgboost.xgb-classifier": "classification",
            "xgboost.xgb-regressor": "regression",
        },
        defaults={
            "classification": {"n_estimators": 100, "max_depth": 6, **_XGBOOST_QUIET},
            "regression": {"n_estimators": 100, **_XGBOOST_QUIET},
        },
    ),
    Algorithm(
        id="lightgbm",
        library="LightGBM",
        module="lightgbm",
        distributions=("lightgbm",),
        estimators={
            "classification": "lightgbm:LGBMClassifier",
            "regression": "lightgbm:LGBMRegressor",
        },
        summary="Gradient-boosted trees, leaf-wise (LightGBM)",
        search_spaces={"classification": _LIGHTGBM, "regression": _LIGHTGBM},
        aliases={
            "lightgbm.lgbm-classifier": "classification",
            "lightgbm.lgbm-regressor": "regression",
        },
        defaults={
            "classification": {"n_estimators": 100, "max_depth": 6, **_LIGHTGBM_QUIET},
            "regression": {"n_estimators": 100, **_LIGHTGBM_QUIET},
        },
    ),
    Algorithm(
        id="catboost",
        library="CatBoost",
        module="catboost",
        distributions=("catboost",),
        estimators={
            "classification": "catboost:CatBoostClassifier",
            "regression": "catboost:CatBoostRegressor",
        },
        summary="Gradient-boosted oblivious trees (CatBoost)",
        search_spaces={"classification": _CATBOOST, "regression": _CATBOOST},
        aliases={
            "catboost.catboost-classifier": "classification",
            "catboost.catboost-regressor": "regression",
        },
        defaults={
            "classification": {"iterations": 100, "depth": 6, **_CATBOOST_QUIET},
            "regression": {"iterations": 100, **_CATBOOST_QUIET},
        },
    ),
    Algorithm(
        id="kmeans",
        library="scikit-learn",
        module="sklearn",
        distributions=_SKLEARN,
        estimators={"clustering": "sklearn.cluster:KMeans"},
        summary="K-means clustering",
        search_spaces={"clustering": (_KMEANS,)},
        aliases={"sklearn.kmeans": "clustering"},
        defaults={"clustering": _KMEANS_DEFAULTS},
    ),
    Algorithm(
        id="minibatch-kmeans",
        library="scikit-learn",
        module="sklearn",
        distributions=_SKLEARN,
        estimators={"clustering": "sklearn.cluster:MiniBatchKMeans"},
        summary="K-means on mini-batches",
        search_spaces={
            "clustering": (_KMEANS, IntParam("batch_size", 256, 4096, default=1024, log=True))
        },
        aliases={"minibatch_kmeans": None, "sklearn.minibatch-kmeans": "clustering"},
        defaults={"clustering": {**_KMEANS_DEFAULTS, "batch_size": 64}},
    ),
    Algorithm(
        id="naive",
        library="ml-framework",
        module="ml_framework",
        distributions=_ML_FRAMEWORK,
        estimators={"forecasting": _SEASONAL_FORECASTER},
        summary="Repeats the last observation (baseline)",
        search_spaces={
            "forecasting": NotTuned("A baseline that repeats the last value; it has no parameters.")
        },
        aliases={"native.naive": "forecasting"},
    ),
    Algorithm(
        id="seasonal-naive",
        library="ml-framework",
        module="ml_framework",
        distributions=_ML_FRAMEWORK,
        estimators={"forecasting": _SEASONAL_FORECASTER},
        summary="Repeats the last season (baseline)",
        search_spaces={
            "forecasting": NotTuned(
                "A baseline that repeats the last season; the season length is the"
                " forecast contract's first seasonal period, not a searched parameter."
            )
        },
        aliases={"native.seasonal-naive": "forecasting"},
    ),
    Algorithm(
        id="autoets",
        library="StatsForecast",
        module="statsforecast",
        distributions=("statsforecast",),
        estimators={"forecasting": "statsforecast.models:AutoETS"},
        summary="Exponential smoothing, components chosen by AICc",
        search_spaces={
            "forecasting": NotTuned(
                "AutoETS chooses its error, trend and season components itself on each"
                " fit; the model template is a fixed, versioned contract parameter."
            )
        },
        aliases={"statsforecast.autoets": "forecasting"},
    ),
    Algorithm(
        id="autoarima",
        library="StatsForecast",
        module="statsforecast",
        distributions=("statsforecast",),
        estimators={"forecasting": "statsforecast.models:AutoARIMA"},
        summary="ARIMA, orders chosen by a bounded stepwise search",
        search_spaces={
            "forecasting": NotTuned(
                "AutoARIMA searches its own orders on each fit, inside the bounds the"
                " contract fixes (max_p, max_q, nmodels...); no tuner searches those bounds."
            )
        },
        aliases={"statsforecast.autoarima": "forecasting"},
    ),
    Algorithm(
        id="mlforecast-random-forest",
        library="MLForecast",
        module="mlforecast",
        distributions=("mlforecast",),
        estimators={"forecasting": "mlforecast:MLForecast"},
        summary="One random forest pooled across series on lag and calendar features",
        search_spaces={
            "forecasting": NotTuned(
                "Lags, tree count and depth are fixed, versioned contract parameters;"
                " backtests compare it with a baseline, not with other configurations."
            )
        },
        aliases={"mlforecast.random-forest": "forecasting"},
    ),
    Algorithm(
        id="prophet",
        library="Prophet",
        module="prophet",
        distributions=("prophet",),
        estimators={"forecasting": "prophet:Prophet"},
        summary="Additive trend and seasonality model (catalog builder only)",
        search_spaces={
            "forecasting": NotTuned(
                "Prior scales and seasonalities are fixed estimator defaults in this"
                " catalog; no tuner searches them."
            )
        },
        aliases={"prophet.prophet": "forecasting"},
        defaults={
            "forecasting": {
                "changepoint_prior_scale": 0.05,
                "seasonality_prior_scale": 10.0,
                "yearly_seasonality": True,
                "weekly_seasonality": True,
            }
        },
    ),
)

_BY_ID: dict[str, Algorithm] = {a.id: a for a in ALGORITHMS}
# Every accepted spelling -> (algorithm, the task the spelling implies or None).
_BY_NAME: dict[str, tuple[Algorithm, Task | None]] = {
    **{a.id: (a, None) for a in ALGORITHMS},
    **{alias: (a, task) for a in ALGORITHMS for alias, task in a.aliases.items()},
}


# Entries added at runtime by register(); the built-in table above never changes.
_REGISTERED: dict[str, Algorithm] = {}
# Each registered factory's fingerprint, taken when it was registered.
_FINGERPRINTS: dict[tuple[str, str], str] = {}
# Guards every runtime-registry table: writers change them together, and
# readers take their snapshot under it, so nobody sees half a registration.
_REGISTRY_LOCK = threading.RLock()


def all_algorithms() -> tuple[Algorithm, ...]:
    """The built-in entries (:data:`ALGORITHMS`), then those registered at runtime."""
    with _REGISTRY_LOCK:
        return (*ALGORITHMS, *_REGISTERED.values())


@dataclass(frozen=True)
class RegisteredEntry:
    """A runtime entry and its registered fingerprints, read together."""

    algorithm: Algorithm
    fingerprints: Mapping[str, str]


def runtime_entries() -> tuple[RegisteredEntry, ...]:
    """Every runtime-registered entry with its fingerprints, as one consistent snapshot.

    For a reader that needs both (``ml_delivery.runner.runtime_digest``): an
    entry registered or removed meanwhile is either wholly in the snapshot or
    wholly out of it.
    """
    with _REGISTRY_LOCK:
        return tuple(
            RegisteredEntry(
                algorithm,
                {
                    task: _FINGERPRINTS[(algorithm.id, task)]
                    for task in algorithm.tasks
                    if (algorithm.id, task) in _FINGERPRINTS
                },
            )
            for algorithm in _REGISTERED.values()
        )


def _merged(first: Algorithm, second: Algorithm) -> Algorithm:
    """One entry holding ``first``'s tasks and ``second``'s (one entry per id and task)."""
    return Algorithm(
        id=first.id,
        library=first.library,
        module=first.module,
        distributions=first.distributions,  # register() refuses a second library
        estimators={**first.estimators, **second.estimators},
        summary=first.summary,
        search_spaces={**first.search_spaces, **second.search_spaces},
        aliases={**first.aliases, **second.aliases},
        defaults={**first.defaults, **second.defaults},
        factories={**first.factories, **second.factories},
    )


def register(algorithm: Algorithm) -> None:
    """Add ``algorithm`` to the catalog for this process (a plug-in algorithm).

    The entry is an ordinary :class:`Algorithm`: it declares its estimator
    class, defaults and tuning, and it is built like every other entry, by
    :func:`build_estimator` and :func:`build_pipeline` (and so by the contract
    factories and the GTM builders), or, for a registered factory, by
    :func:`build_with_factory`. The published tables list only the built-in
    entries.

    An id already registered at runtime for other tasks gains the new ones:
    the catalog holds one entry per (id, task). Every task of an id comes from
    one library, because a contract records one library version per id.

    Its defaults must be JSON values (numbers, strings, booleans, ``None``,
    lists and objects of them): they are part of a run's identity, and only a
    JSON value describes itself the same way in every process.

    Raises:
        ValueError: The id is a built-in one, the id is already registered
            for one of these tasks, an alias is already an id or old spelling
            of another entry, a default is not a JSON value, or a factory has
            no stable identity (:func:`factory_fingerprint`).
    """
    try:
        json.dumps({task: dict(values) for task, values in algorithm.defaults.items()})
    except (TypeError, ValueError) as error:
        raise ValueError(f"{algorithm.id}: estimator defaults must be JSON values") from error
    fingerprints: dict[str, str] = {}
    for task in algorithm.estimators:
        if task in algorithm.factories:
            continue
        # The run identity describes the estimator class as registered; refuse
        # one it cannot describe now, rather than fail every later run.
        try:
            fingerprints[task] = _estimator_class_fingerprint(algorithm, task)
        except ValueError as error:
            raise ValueError(f"{algorithm.id} {task}: {error}") from error
    for task, factory in algorithm.factories.items():
        try:
            fingerprints[task] = factory_fingerprint(factory)
        except ValueError as error:
            raise ValueError(
                f"{algorithm.id} {task}: {error}; a run built with it could not be told"
                " apart from one built otherwise"
            ) from error
    with _REGISTRY_LOCK:
        existing = _REGISTERED.get(algorithm.id)
        if existing is None and algorithm.id in _BY_NAME:
            raise ValueError(f"algorithm {algorithm.id!r} is already in the catalog")
        if existing is not None:
            both = sorted(set(existing.tasks) & set(algorithm.tasks))
            if both:
                raise ValueError(
                    f"algorithm {algorithm.id!r} is already in the catalog for {both[0]}"
                )
            if existing.distributions != algorithm.distributions:
                # A contract records one library version per id (library_version).
                raise ValueError(
                    f"algorithm {algorithm.id!r} is provided by {existing.distributions[0]};"
                    f" a task from another library ({algorithm.distributions[0]}) needs its"
                    " own id"
                )
        for alias in algorithm.aliases:
            taken = _BY_NAME.get(alias)
            if alias == algorithm.id or (taken is not None and taken[0].id != algorithm.id):
                raise ValueError(f"algorithm {alias!r} is already in the catalog")
        entry = algorithm if existing is None else _merged(existing, algorithm)
        _install(entry)
        for factory_task, digest in fingerprints.items():
            _FINGERPRINTS[(entry.id, factory_task)] = digest


def _install(entry: Algorithm) -> None:
    """Point every lookup at ``entry`` (the caller holds the registry lock)."""
    _REGISTERED[entry.id] = entry
    _BY_ID[entry.id] = entry
    _BY_NAME[entry.id] = (entry, None)
    for alias, task in entry.aliases.items():
        _BY_NAME[alias] = (entry, task)


#: Called with ``(algorithm_id, tasks)`` whenever :func:`unregister` removes tasks.
_UNREGISTER_LISTENERS: list[Callable[[str, tuple[str, ...]], None]] = []


def on_unregister(listener: Callable[[str, tuple[str, ...]], None]) -> None:
    """Call ``listener(algorithm_id, tasks)`` whenever runtime tasks are removed.

    For state kept about a registration outside the catalog (the registry
    layer's allow-listed artifact classes), so it goes with the entry.
    """
    _UNREGISTER_LISTENERS.append(listener)


def unregister(algorithm_id: str, task: str | None = None) -> None:
    """Remove an entry :func:`register` added, or only its ``task``.

    A built-in entry cannot be removed.

    Raises:
        KeyError: ``algorithm_id`` was not registered at runtime, or not for ``task``.
    """
    with _REGISTRY_LOCK:
        algorithm = _REGISTERED[algorithm_id]
        if task is not None and task not in algorithm.estimators:
            raise KeyError(f"{algorithm_id} is not registered for {task}")
        removed = tuple(algorithm.tasks) if task is None else (task,)
        for listener in _UNREGISTER_LISTENERS:
            listener(algorithm.id, removed)
        del _REGISTERED[algorithm_id]
        del _BY_ID[algorithm.id]
        for each in algorithm.tasks if task is None else (task,):
            _FINGERPRINTS.pop((algorithm.id, each), None)
        for name in (algorithm.id, *algorithm.aliases):
            del _BY_NAME[name]
        if task is None or set(algorithm.tasks) == {task}:
            return
        keep = [t for t in algorithm.tasks if t != task]
        _install(
            Algorithm(
                id=algorithm.id,
                library=algorithm.library,
                module=algorithm.module,
                distributions=algorithm.distributions,
                estimators={t: algorithm.estimators[t] for t in keep},
                summary=algorithm.summary,
                search_spaces={t: algorithm.search_spaces[t] for t in keep},
                aliases={a: t for a, t in algorithm.aliases.items() if t is None or t in keep},
                defaults={t: v for t, v in algorithm.defaults.items() if t in keep},
                factories={t: f for t, f in algorithm.factories.items() if t in keep},
            )
        )


#: A process-specific address in a repr (``<_io.TextIOWrapper ... at 0x10a2...>``).
_ADDRESS = re.compile(r"0x[0-9a-fA-F]{6,}")
#: Values described by their repr, which carries their whole value.
_PLAIN = (type(None), bool, int, float, complex, str, bytes, enum.Enum)


class _Unstable(ValueError):
    """A value that cannot be described the same way in every process."""


def _object_state(value: object, seen: frozenset[int]) -> str:
    """A plain object's class and attributes, or :class:`_Unstable`.

    Only objects whose whole state is in ``__dict__`` qualify: a class with
    ``__slots__`` anywhere in its hierarchy keeps state a description would miss.
    """
    kind = type(value)
    if any("__slots__" in vars(base) for base in kind.__mro__ if base is not object):
        raise _Unstable(f"{kind.__qualname__} keeps its state in __slots__")
    state = getattr(value, "__dict__", None)
    if not isinstance(state, dict):
        raise _Unstable(f"{kind.__qualname__} has no attributes to describe it by")
    # The user's own class in full (its settings and methods, which the object
    # reads through attribute lookup); a library class by name.
    if _is_library(kind):
        described_class = f"{kind.__module__}.{kind.__qualname__}"
    else:
        described_class = _fingerprint(kind, seen)
    return f"object {described_class}" + _stable(dict(state), seen)


def _stable(value: object, seen: frozenset[int] = frozenset()) -> str:
    """``value`` described the same way in every process, or :class:`_Unstable`.

    A closed set of forms: plain values (numbers, strings, enums, ``None``) by
    repr; lists, tuples, sets and dicts element by element; functions,
    partials and bound methods by what they do (:func:`factory_fingerprint`);
    classes and modules by name; and other objects by their class and
    attributes, unless their state is out of reach (``__slots__``). Anything
    else is refused rather than guessed.
    """
    if id(value) in seen:
        return "<recursion>"
    if isinstance(value, types.FunctionType | types.MethodType | functools.partial):
        # _fingerprint guards recursion itself; marking it seen here would
        # make it describe the function as "<recursion>" and lose its body.
        return _fingerprint(value, seen)
    if isinstance(value, type):
        # A class of the user's own is bound by its code (same caveat as
        # above); a library class by name, its version recorded with the run.
        if not _is_library(value):
            return _fingerprint(value, seen)
        return f"class {value.__module__}.{value.__qualname__}"
    seen = seen | {id(value)}
    if isinstance(value, _PLAIN):
        return f"{type(value).__qualname__}:{value!r}"
    if isinstance(value, list | tuple):
        return f"{type(value).__name__}[" + ",".join(_stable(v, seen) for v in value) + "]"
    if isinstance(value, set | frozenset):
        return f"{type(value).__name__}{{" + ",".join(sorted(_stable(v, seen) for v in value)) + "}"
    if isinstance(value, dict):
        items = sorted((_stable(k, seen), _stable(v, seen)) for k, v in value.items())
        return "dict{" + ",".join(f"{k}:{v}" for k, v in items) + "}"
    if isinstance(value, types.ModuleType):
        return f"module {value.__name__}"
    if isinstance(value, types.BuiltinFunctionType):
        return f"builtin {getattr(value, '__module__', None)}.{value.__qualname__}"
    if isinstance(value, types.CodeType):
        return _code_digest(value)
    if _is_library(type(value)):
        return _library_value(value, seen)
    return _object_state(value, seen)


def _array_value(value: object, seen: frozenset[int]) -> str | None:
    """An array's dtype, shape and contents, or ``None`` if ``value`` is not an array.

    Raw bytes only when they are the values: an array holding Python objects
    has pointers for bytes, which differ in every process, so its values are
    described instead (nested lists and tuples, through :func:`_stable`).
    """
    tobytes = getattr(value, "tobytes", None)
    dtype = getattr(value, "dtype", None)
    shape = getattr(value, "shape", None)
    if not callable(tobytes) or dtype is None or shape is None:
        return None
    if getattr(dtype, "hasobject", False):
        tolist = getattr(value, "tolist", None)
        if not callable(tolist):
            raise _Unstable(f"{type(value).__qualname__} holds objects it cannot list")
        return f"{dtype}|{shape}|{_stable(tolist(), seen)}"
    content = tobytes()
    if not isinstance(content, bytes):
        return None
    return f"{dtype}|{shape}|{hashlib.sha256(content).hexdigest()}"


def _pandas_value(value: object, seen: frozenset[int]) -> str | None:
    """A pandas DataFrame, Series or Index by labels, dtypes and values, else ``None``."""
    pandas = sys.modules.get("pandas")
    if pandas is None:
        return None
    if isinstance(value, pandas.DataFrame):
        columns = _stable(list(value.columns), seen)
        dtypes = _stable([str(d) for d in value.dtypes], seen)
        index = _stable(value.index.tolist(), seen)
        rows = _stable(value.to_numpy(dtype=object).tolist(), seen)
        return f"DataFrame|{columns}|{dtypes}|{index}|{rows}"
    if isinstance(value, pandas.Series):
        index = _stable(value.index.tolist(), seen)
        values = _stable(value.tolist(), seen)
        return f"Series|{value.name!r}|{value.dtype}|{index}|{values}"
    if isinstance(value, pandas.Index):
        return f"Index|{value.dtype}|{_stable(value.tolist(), seen)}"
    return None


def _library_value(value: object, seen: frozenset[int]) -> str:
    """A value of a library class: its class (with version) and whatever describes it.

    A pandas DataFrame, Series or Index by its labels, dtypes and values,
    and an array (``numpy.ndarray``) by its dtype, shape and contents: its
    bytes, or, when it holds Python objects (``dtype=object``, a structured
    dtype with object fields), whose bytes are pointers, its values. An
    object whose state is in ``__dict__`` is described by it. Otherwise its repr, when
    the repr carries the value (``re.compile('\\d+')``,
    ``datetime.timezone.utc``) rather than an address; an object with neither
    (a stream such as ``sys.stderr``) is plumbing, named by its class.
    """
    kind = _library_class(type(value))
    table = _pandas_value(value, seen)
    if table is not None:
        return f"{kind}|{table}"
    array = _array_value(value, seen)
    if array is not None:
        return f"{kind}|{array}"
    try:
        return f"{kind}|{_object_state(value, seen)}"
    except _Unstable:
        pass
    described = repr(value)
    if _ADDRESS.search(described):
        return f"{kind}|opaque"
    return f"{kind}|{described}"


def _constant(value: object) -> str:
    """A compiled constant, described the same way under every hash seed.

    ``x in {"a", "b"}`` compiles to a ``frozenset`` constant whose repr order
    depends on the seed, so sets are sorted; tuples and nested code recurse.
    """
    if isinstance(value, types.CodeType):
        return _code_digest(value)
    if isinstance(value, frozenset | set):
        return "frozenset{" + ",".join(sorted(_constant(v) for v in value)) + "}"
    if isinstance(value, tuple):
        return "(" + ",".join(_constant(v) for v in value) + ")"
    return repr(value)


def _code_digest(code: types.CodeType) -> str:
    """A digest of ``code``'s bytecode, names and constants, nested code included."""
    digest = hashlib.sha256()
    digest.update(code.co_code)
    digest.update(repr((code.co_names, code.co_varnames, code.co_freevars)).encode())
    for constant in code.co_consts:
        digest.update(_constant(constant).encode())
    return digest.hexdigest()


def _library_roots() -> tuple[Path, ...]:
    """Where installed libraries and the standard library live.

    Their code is bound by the library versions a run records, so a factory
    defined there is not hashed by file.
    """
    import site
    import sysconfig

    paths = {*site.getsitepackages(), site.getusersitepackages()}
    paths |= {sysconfig.get_paths()[key] for key in ("stdlib", "platstdlib", "purelib")}
    return tuple(Path(path).resolve() for path in paths if path)


def _source_file(obj: object) -> Path | None:
    """The source file ``obj`` was defined in, when one exists on disk."""
    code = getattr(obj, "__code__", None)
    filename = code.co_filename if isinstance(code, types.CodeType) else None
    if filename is None and isinstance(obj, types.ModuleType):
        filename = getattr(obj, "__file__", None)
    if filename is None and isinstance(obj, type):
        filename = next(
            (
                member.__code__.co_filename
                for member in vars(obj).values()
                if isinstance(member, types.FunctionType)
            ),
            None,
        )
        if filename is None:
            try:
                filename = inspect.getsourcefile(obj)
            except TypeError:  # a builtin class has no source file
                filename = None
    if not filename or not Path(filename).is_file():
        return None
    return Path(filename).resolve()


def _is_library(obj: object) -> bool:
    """Whether ``obj`` is library code (installed packages, the standard library).

    Builtins count as library code. The user's code, with a file or without
    one (defined in a notebook or compiled from a string), does not.
    """
    if isinstance(obj, types.BuiltinFunctionType):
        return True
    if isinstance(obj, type) and obj.__module__ == "builtins":
        return True
    path = _source_file(obj)
    if path is None:
        # No Python source: a built-in module, or a class of a C extension
        # (``_io.TextIOWrapper``, ``numpy.ndarray``). Classify it by the module
        # that defines it, which is library code when it is built in or its
        # file (a ``.so`` too) lies in the standard library or site-packages.
        module_name = obj.__name__ if isinstance(obj, types.ModuleType) else None
        if module_name is None and isinstance(obj, type):
            module_name = obj.__module__
        if module_name is None:
            return False
        return _is_library_module(module_name)
    return any(path.is_relative_to(r) for r in _library_roots())


def _is_library_module(name: str) -> bool:
    """Whether module ``name`` is built in, or its file lies among the library roots."""
    top = name.partition(".")[0]
    if name in sys.builtin_module_names or top in sys.builtin_module_names:
        return True
    module = sys.modules.get(name) or sys.modules.get(top)
    filename = getattr(module, "__file__", None) if module is not None else None
    if filename is None:
        spec = getattr(module, "__spec__", None)
        filename = getattr(spec, "origin", None)
    if not filename or not Path(filename).exists():
        return False
    path = Path(filename).resolve()
    return any(path.is_relative_to(r) for r in _library_roots())


def _source_digest(obj: object) -> str:
    """A digest of the source file ``obj`` is defined in, if it is the user's own code.

    The whole file is bound, so a module setting, a helper or a class next
    to the factory changes the digest when edited. Library code (site
    packages, the standard library) and code with no file give ``""``.
    """
    path = _source_file(obj)
    if path is None or _is_library(obj):
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _object_setting(value: object, seen: frozenset[int]) -> str:
    """A module-level object a factory reads, as a setting.

    A config object (of the user's own class, or a library one such as an
    ``argparse.Namespace``) is bound by its attributes. The user's own object
    that cannot be described is refused. A library object whose state cannot
    be read (a logger holding a lock) is named instead: it configures
    plumbing, not the model, and refusing it would refuse every factory that
    logs.
    """
    try:
        return _stable(value, seen)
    except _Unstable:
        if not _is_library(type(value)):
            raise
        kind = type(value)
        return f"opaque {kind.__module__}.{kind.__qualname__}"


#: Marks an attribute a module does not have.
_MISSING = object()


def _is_value(value: object) -> bool:
    """Whether ``value`` is a plain setting: a number, string, enum or container."""
    return isinstance(value, _PLAIN + (tuple, frozenset, list, dict, set))


def _module_reads(module: types.ModuleType, names: set[str], seen: frozenset[int]) -> str:
    """A user module as a factory reads it: its file and the attributes it names.

    ``names`` are every name the factory's code uses (``config.SIZE`` puts
    ``SIZE`` there), so a setting changed at startup, after the file was
    written, is bound by its current value. A library module adds nothing.
    """
    if _is_library(module):
        return f"module {module.__name__}"
    if id(module) in seen:
        return f"module {module.__name__}|<recursion>"
    seen = seen | {id(module)}
    values: dict[str, str] = {}
    for attribute in sorted(names):
        value = vars(module).get(attribute, _MISSING)
        if value is _MISSING:
            continue
        if isinstance(value, types.ModuleType):
            # A submodule it reaches through (package.helper.trees): follow it.
            values[attribute] = _module_reads(value, names, seen)
            continue
        if _is_value(value) or isinstance(
            value, types.FunctionType | functools.partial | type | staticmethod | property
        ):
            values[attribute] = _member(value, seen)
        else:
            values[attribute] = _object_setting(value, seen)
    return f"module {module.__name__}|{_source_digest(module)}|{sorted(values.items())!r}"


def _code_names(code: types.CodeType) -> set[str]:
    """Every global and attribute name ``code`` and its nested code use."""
    names = set(code.co_names)
    for constant in code.co_consts:
        if isinstance(constant, types.CodeType):
            names |= _code_names(constant)
    return names


def _imported_modules(code: types.CodeType) -> set[tuple[str, int, tuple[str, ...]]]:
    """The imports ``code`` (and its nested code) makes, as ``(name, level, fromlist)``.

    ``level`` is the number of leading dots of a relative import
    (``from . import helper`` is ``("", 1, ("helper",))``). The compiler
    loads the level and then the ``fromlist`` as constants just before
    ``IMPORT_NAME``.
    """
    found: set[tuple[str, int, tuple[str, ...]]] = set()
    instructions = list(dis.get_instructions(code))
    for index, instruction in enumerate(instructions):
        if instruction.opname != "IMPORT_NAME" or not isinstance(instruction.argval, str):
            continue
        level = instructions[index - 2].argval if index >= 2 else 0
        fromlist = instructions[index - 1].argval if index >= 1 else None
        names: tuple[str, ...] = ()
        if isinstance(fromlist, tuple):
            names = tuple(n for n in fromlist if isinstance(n, str))
        found.add((instruction.argval, level if isinstance(level, int) else 0, names))
    for constant in code.co_consts:
        if isinstance(constant, types.CodeType):
            found |= _imported_modules(constant)
    return found


def _unloadable_module(name: str) -> str:
    """A module that fails to import, by its source file (found without running it)."""
    try:
        spec = importlib.util.find_spec(name)
    except Exception:  # noqa: BLE001 - a parent package may fail to import too
        return f"module {name}|not loadable"
    origin = spec.origin if spec is not None else None
    if not origin or not Path(origin).is_file():
        return f"module {name}|not found"
    return f"module {name}|{hashlib.sha256(Path(origin).read_bytes()).hexdigest()}"


def _is_submodule(name: str) -> bool:
    """Whether ``name`` is an importable submodule (found without importing it)."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _absolute_name(name: str, level: int, factory: types.FunctionType) -> str:
    """The absolute module name of an import made inside ``factory``.

    Raises:
        ImportError: A relative import outside any package.
    """
    if level == 0:
        return name
    package = factory.__globals__.get("__package__") or ""
    if not package:
        module_name = str(factory.__globals__.get("__name__", ""))
        package = module_name.rpartition(".")[0]
    if not package:
        raise ImportError(f"relative import of {name!r} outside a package")
    return importlib.util.resolve_name("." * level + name, package)


def _referenced_settings(factory: types.FunctionType, seen: frozenset[int]) -> str:
    """What ``factory``'s module-level names refer to: settings, helpers and modules.

    Values (settings, config dicts, config objects of the user's own
    classes) are bound by value, the user's functions and classes by their
    own fingerprint (so an imported helper's edits count, with or without a
    source file), and modules by their source file when it is the user's own
    code. Library objects add nothing the recorded library versions do not
    already bind. Mutable values are read as they are when the factory is
    registered: :func:`register` fingerprints it once, so a factory that
    appends to a log as it builds keeps its identity, and a setting changed
    later takes effect (and changes the identity) when registered again.
    """
    names = _code_names(factory.__code__)
    described: dict[str, str] = {}
    # Modules imported inside the function (``from helpers import trees``)
    # are local names, not globals: find each by the import's module name,
    # loaded or not (a helper imported only when the factory runs).
    # A module imported inside the function is imported here, so it is always
    # described loaded and in full (the names it provides, followed into their
    # own files, re-exports included), the same before and after the factory
    # first runs and whatever the process imported before.
    for relative, level, fromlist in sorted(_imported_modules(factory.__code__)):
        name = "." * level + relative
        try:
            absolute = _absolute_name(relative, level, factory)
        except ImportError:
            described[f"import {name}"] = f"module {name}|outside a package"
            continue
        try:
            imported = importlib.import_module(absolute)
            # ``from package import helper`` imports the submodule too, as the
            # import would (a library package's are left to its version).
            for attribute in fromlist if not _is_library(imported) else ():
                submodule = f"{absolute}.{attribute}"
                if attribute not in vars(imported) and _is_submodule(submodule):
                    importlib.import_module(submodule)
        except Exception:  # noqa: BLE001 - an optional import may fail any way it likes
            # A guarded optional import (a GPU library) can fail to load here,
            # on a branch the factory never takes: bind it by its file instead.
            described[f"import {name}"] = _unloadable_module(absolute)
            continue
        described[f"import {name}"] = _module_reads(imported, names, seen)
    for name in sorted(names):
        if name not in factory.__globals__:
            continue  # an attribute or a builtin, not a module-level name
        value = factory.__globals__[name]
        if isinstance(value, _PLAIN + (tuple, frozenset, list, dict, set)):
            # A setting (N_TREES = 100, CONFIG = {...}), as it is when the
            # factory is registered (register() fingerprints it once).
            described[name] = _stable(value, seen)
        elif isinstance(value, functools.partial) or (
            isinstance(value, types.FunctionType | type) and not _is_library(value)
        ):
            # A helper of the user's own, with or without a file: bound by
            # what it does, transitively.
            described[name] = _fingerprint(value, seen)
        elif isinstance(value, types.FunctionType | type):
            # A library function or class: its version is recorded with the run.
            described[name] = f"{value.__module__}.{value.__qualname__}"
        elif isinstance(value, types.ModuleType):
            # A module it reads from (``config.SIZE``): for user code, its file
            # and the current value of each attribute the code names.
            described[name] = _module_reads(value, names, seen)
        else:
            described[name] = _object_setting(value, seen)
    return repr(sorted(described.items()))


#: Class attributes Python sets itself, which say nothing about what a class builds.
_CLASS_BOOKKEEPING = frozenset(
    {
        "__module__",
        "__qualname__",
        "__doc__",
        "__dict__",
        "__weakref__",
        "__firstlineno__",
        "__static_attributes__",
        "__annotations__",
        "__type_params__",
        # Generic bases (class F(dict[str, Any])), recorded by the typing machinery.
        "__orig_bases__",
        "__parameters__",
        # abc.ABCMeta's own state, recomputed from the class's methods.
        "_abc_impl",
        "__abstractmethods__",
        # dataclasses' metadata, derived from the fields (whose defaults are
        # class attributes, bound by value) and the generated methods.
        "__dataclass_params__",
        "__dataclass_fields__",
        "__match_args__",
    }
)


def _is_dunder_data(name: str) -> bool:
    """Whether ``name`` is a class attribute Python manages (not a setting)."""
    return name in _CLASS_BOOKKEEPING


def _member(member: object, seen: frozenset[int]) -> str:
    """One member of a user class: a method by fingerprint, anything else by value."""
    if isinstance(member, staticmethod | classmethod):
        member = member.__func__
    if isinstance(member, property):
        return "property:" + ",".join(
            _fingerprint(f, seen) if f is not None else "-"
            for f in (member.fget, member.fset, member.fdel)
        )
    if isinstance(member, types.FunctionType):
        return _fingerprint(member, seen)
    return _stable(member, seen)


@functools.cache
def _distributions_of() -> Mapping[str, list[str]]:
    """Top-level module -> the installed distributions that provide it (read once)."""
    return importlib.metadata.packages_distributions()


def _library_class(cls: type) -> str:
    """A library class by its module, name and the version of the distribution behind it.

    Any installed package counts, not only the catalog's libraries (a custom
    estimator installed from a wheel, say), so upgrading it changes a run's
    identity. The standard library and builtins are named without a version.
    """
    top = cls.__module__.partition(".")[0]
    versions = []
    for distribution in sorted(_distributions_of().get(top, [])):
        try:
            versions.append(f"{distribution}=={importlib.metadata.version(distribution)}")
        except importlib.metadata.PackageNotFoundError:
            continue
    # Its own plain Python methods by code too (descriptors, slots and C
    # methods are skipped): a plug-in installed into site-packages without a
    # version bump still changes the identity when its code changes.
    methods = sorted(
        f"{name}:{_code_digest(member.__code__)}"
        for name, member in vars(cls).items()
        if isinstance(member, types.FunctionType)
    )
    return f"library {cls.__module__}.{cls.__qualname__}|{','.join(versions)}|{','.join(methods)}"


def _fingerprint(factory: object, seen: frozenset[int]) -> str:
    """The digest :func:`factory_fingerprint` returns (``seen`` guards recursion)."""
    if id(factory) in seen:
        return "<recursion>"
    seen = seen | {id(factory)}
    if isinstance(factory, functools.partial):
        parts = [
            "partial",
            _stable(factory.func, seen),
            _stable(factory.args, seen),
            _stable(dict(factory.keywords), seen),
        ]
    elif isinstance(factory, types.MethodType):
        bound = factory.__self__
        owner = bound if isinstance(bound, type) else type(bound)
        parts = [
            "method",
            _stable(factory.__func__, seen),
            _stable(bound, seen),
            # The class it is bound through: its settings and other methods,
            # which the method may read through self (the user's own class).
            _fingerprint(owner, seen) if not _is_library(owner) else owner.__qualname__,
        ]
    elif isinstance(factory, types.FunctionType):
        cells = [c.cell_contents for c in factory.__closure__ or ()]
        names = _code_names(factory.__code__)
        parts = [
            "function",
            _code_digest(factory.__code__),
            _stable(factory.__defaults__, seen),
            _stable(factory.__kwdefaults__, seen),
            # A captured module (a config module) by what the code reads from it.
            repr(
                [
                    _module_reads(cell, names, seen)
                    if isinstance(cell, types.ModuleType)
                    else _stable(cell, seen)
                    for cell in cells
                ]
            ),
            _referenced_settings(factory, seen),
            _source_digest(factory),
        ]
    elif isinstance(factory, type):
        # A class used as the factory: its name and file, and each class in its
        # MRO, decided class by class. The user's own class is bound by every
        # member: each method's full fingerprint (code, defaults, closure, what
        # it reads) and each class attribute's value. A library class (the
        # factory itself, or a base of a user class: CatBoostClassifier, dict,
        # a slotted class) is bound by its name and its installed
        # distribution's version, its members never walked: C descriptors or
        # slots have no stable description, and an upgrade changes the version.
        methods: list[tuple[str, str]] = []
        for klass in factory.__mro__:
            if klass is object:
                continue
            if _is_library(klass):
                methods.append((klass.__qualname__, _library_class(klass)))
                continue
            methods.extend(
                (f"{klass.__qualname__}.{name}", _member(member, seen))
                for name, member in vars(klass).items()
                if not _is_dunder_data(name)
            )
        methods.sort()
        parts = [
            "class",
            f"{factory.__module__}.{factory.__qualname__}",
            repr(methods),
            _source_digest(factory),
        ]
    elif isinstance(factory, types.BuiltinFunctionType):
        parts = ["builtin", _stable(factory, seen)]
    else:
        # A factory object: its class, what its __call__ does, and its state.
        kind = type(factory)
        # The nearest __call__ in the class hierarchy (read off the class, not called).
        call = next((vars(b)["__call__"] for b in kind.__mro__ if "__call__" in vars(b)), None)
        parts = [
            "callable",
            # The user's own class in full (members, settings, what its methods
            # read); a library class by its __call__ code.
            _fingerprint(kind, seen)
            if not _is_library(kind)
            else (_code_digest(call.__code__) if isinstance(call, types.FunctionType) else ""),
            _object_state(factory, seen),
        ]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def artifact_classes(algorithm_id: str, task: str) -> frozenset[type]:
    """The classes a saved model of ``algorithm_id`` holds, for an unpickler's allow-list.

    The entry's estimator class (empty for one a registered factory builds,
    whose registration lists its own). Returned to be recognised in a saved
    artifact, not constructed: build with :func:`build_estimator`.

    Raises:
        ValueError: An unknown id.
    """
    algorithm, resolved = resolve(algorithm_id, task)
    if resolved in algorithm.factories:
        return frozenset()
    return frozenset({estimator_class(algorithm.id, resolved)})


def estimator_fingerprint(algorithm_id: str, task: str) -> str:
    """A digest of the estimator class an entry builds: its methods' code and source file.

    For a plug-in whose estimator is the user's own class, so editing the
    class changes a run's identity although its ``module:Class`` path stays.
    A class that cannot be imported is recorded as such (building it fails
    anyway, with the import error).

    Raises:
        ValueError: An unknown id, or one a registered factory builds.
    """
    algorithm, resolved = resolve(algorithm_id, task)
    return _estimator_class_fingerprint(algorithm, resolved)


def _estimator_class_fingerprint(algorithm: Algorithm, task: Task) -> str:
    """:func:`estimator_fingerprint` for an entry that may not be installed yet.

    Raises:
        ValueError: The class has no stable identity.
    """
    module_name, _, class_name = algorithm.estimators[task].partition(":")
    try:
        cls = getattr(importlib.import_module(module_name), class_name)
    except (ImportError, AttributeError) as error:
        return f"unimportable: {type(error).__name__}"
    return factory_fingerprint(cls)


def factory_fingerprint(factory: object) -> str:
    """A digest of what a registered factory does, the same in every process on one Python.

    A factory must be one of a closed set of forms, each described by
    everything that decides what it builds and never by an address or a
    source path:

    - a function: its bytecode, names and constants (nested functions
      included), default arguments, the values its closure captured, the
      plain module-level settings it reads, and its source file;
    - a ``functools.partial``: its function, arguments and keywords;
    - a bound method: its function and the object it is bound to;
    - a class: its name, the code of its methods and its source file;
    - a builtin: its qualified name;
    - a callable object: its class's ``__call__``, its attributes and the
      class's source file.

    A source file is bound whole (any edit to it retrains), unless it is
    library code, which the run's library versions bind instead.

    Captured values follow the same rules (:func:`_stable`). An unchanged
    factory gives the same digest in every process, and one with other code
    or other settings a different digest.

    Raises:
        ValueError: The factory is, or captures, something that cannot be
            described this way (an object keeping state in ``__slots__``, or
            one with no attributes), so it has no stable identity.
    """
    try:
        return _fingerprint(factory, frozenset())
    except _Unstable as error:
        raise ValueError(f"the factory has no stable identity: {error}") from error


#: What a model built for each task must be able to do.
_TASK_METHODS: dict[str, tuple[str, ...]] = {
    "classification": ("fit", "predict"),
    "regression": ("fit", "predict"),
    "clustering": ("fit", "predict"),
    "forecasting": ("fit", "predict"),
}
#: What each declared capability needs, on top of the task's methods.
_CAPABILITY_METHODS: dict[str, tuple[str, ...]] = {"predict_proba": ("predict_proba",)}


def registered_fingerprint(algorithm_id: str, task: str) -> str:
    """The fingerprint of what a runtime entry builds for ``algorithm_id`` and ``task``.

    Its registered factory (:func:`factory_fingerprint`) or its estimator
    class (:func:`estimator_fingerprint`), taken once, when it was
    registered: the run identity is the plug-in as registered, so state it
    changes while building, or modules it imports later, do not move it.

    Raises:
        KeyError: The id is not registered at runtime for that task.
    """
    with _REGISTRY_LOCK:
        algorithm, resolved = resolve(algorithm_id, task)
        return _FINGERPRINTS[(algorithm.id, resolved)]


def has_factory(algorithm_id: str, task: str) -> bool:
    """Whether a registered factory builds ``algorithm_id`` for ``task``."""
    found = _lookup(algorithm_id, task)
    return found is not None and found[1] in found[0].factories


def build_with_factory(algorithm_id: str, task: str, spec: Any, dataset: Any) -> Any:
    """Build ``spec``'s model with the factory registered for ``algorithm_id`` and ``task``.

    This is the only place a registered factory is called (a test fails on
    any other module that calls one). What it returns is checked against the
    task and the capabilities ``spec`` declares: every model needs ``fit``
    and ``predict``, and one whose contract declares ``predict_proba`` (as
    binary training does) needs ``predict_proba`` too.

    Raises:
        ValueError: No factory is registered for that id and task.
        TypeError: The factory returned something the task cannot use.
    """
    algorithm, resolved = resolve(algorithm_id, task)
    factory = algorithm.factories.get(resolved)
    if factory is None:
        raise ValueError(f"{algorithm.id} {resolved} has no registered factory")
    model = factory(spec, dataset)
    needed = list(_TASK_METHODS[resolved])
    for capability in getattr(spec, "capabilities", ()):
        needed.extend(_CAPABILITY_METHODS.get(capability, ()))
    missing = [m for m in needed if not callable(getattr(model, m, None))]
    if missing:
        raise TypeError(
            f"the factory registered for {algorithm.id} {resolved} returned"
            f" {type(model).__name__}, which has no {', '.join(missing)}"
        )
    return model


def algorithm_ids(task: str | None = None, *, library: str | None = None) -> tuple[str, ...]:
    """Canonical ids in catalog order, optionally only those for ``task`` or ``library``.

    Entries registered at runtime come after the built-in ones.
    """
    return tuple(
        a.id
        for a in all_algorithms()
        if (task is None or task in a.estimators) and (library is None or a.library == library)
    )


def get(algorithm_id: str) -> Algorithm:
    """The catalog entry for a canonical id (``KeyError`` for anything else)."""
    return _BY_ID[algorithm_id]


def _lookup(name: str, task: str | None) -> tuple[Algorithm, Task] | None:
    """The algorithm and task ``name`` means for ``task``, or ``None``."""
    found = _BY_NAME.get(name)
    if found is None:
        return None
    algorithm, implied = found
    if task is None:
        return algorithm, implied or algorithm.tasks[0]
    if implied is not None and implied != task:
        return None
    for each in algorithm.tasks:
        if each == task:
            return algorithm, each
    return None


def implied_task(name: str) -> Task | None:
    """The task an old spelling names (``sklearn.ridge`` names regression), else ``None``."""
    found = _BY_NAME.get(name)
    return None if found is None else found[1]


def canonical_id(name: str, task: str | None = None) -> str | None:
    """The canonical id for ``name`` (an id or an old spelling), or ``None``.

    With ``task``, ``None`` also when the algorithm has no estimator for that
    task or the old spelling named another task.
    """
    found = _lookup(name, task)
    return None if found is None else found[0].id


def resolve(name: str, task: str | None = None) -> tuple[Algorithm, Task]:
    """The algorithm and task ``name`` means; the one place names are normalised.

    Without ``task``, a spelling that named a task gives that task and any other
    name gives the algorithm's default (first) task.

    Raises:
        ValueError: ``name`` is not an id or old spelling, or (with ``task``)
            not one for that task.
    """
    found = _lookup(name, task)
    if found is None:
        allowed = algorithm_ids(task)
        kind = f"{task} algorithm" if task else "algorithm"
        raise ValueError(f"unknown {kind} {name!r}; choose one of: " + ", ".join(allowed))
    return found


#: Why an entry built by a registered factory has no class or defaults here.
_FACTORY_BUILT = (
    "{} {} is built by its registered factory from a contract;"
    " build it with ml_framework.model_registry.make_model"
)


def estimator_class(algorithm_id: str, task: str) -> type:
    """Import and return the estimator class for a canonical id and task.

    Raises:
        ValueError: An unknown id, or one a registered factory builds.
    """
    algorithm, resolved = resolve(algorithm_id, task)
    if resolved in algorithm.factories:
        raise ValueError(_FACTORY_BUILT.format(algorithm.id, resolved))
    module_name, _, class_name = algorithm.estimators[resolved].partition(":")
    cls: type = getattr(importlib.import_module(module_name), class_name)
    return cls


#: CatBoost's names for scikit-learn's size arguments (it refuses both spellings at once).
_CATBOOST_NAMES = {"n_estimators": "iterations", "max_depth": "depth"}
#: CatBoost's largest supported tree depth.
_CATBOOST_MAX_DEPTH = 16


def parameter_names(algorithm_id: str, task: str) -> frozenset[str] | None:
    """The constructor arguments of the estimator for ``algorithm_id`` and ``task``.

    Read from the class signature; nothing is constructed. ``None`` when the
    constructor also takes ``**kwargs``, so any keyword is accepted.

    Raises:
        ValueError: ``algorithm_id`` is not an id or old spelling for ``task``.
    """
    cls = estimator_class(algorithm_id, task)
    signature = inspect.signature(cls)
    if any(p.kind is p.VAR_KEYWORD for p in signature.parameters.values()):
        return None
    return frozenset(
        name
        for name, parameter in signature.parameters.items()
        if name != "self"
        and parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
    )


def defaults(algorithm_id: str, task: str) -> dict[str, Any]:
    """A copy of the estimator defaults declared for ``algorithm_id`` and ``task``.

    Old spellings are accepted.

    Raises:
        ValueError: ``algorithm_id`` is not an id or old spelling for ``task``,
            or the entry declares no defaults for it (a forecaster that
            :func:`ml_framework.forecast_models.make_forecaster` builds).
    """
    algorithm, resolved = resolve(algorithm_id, task)
    if resolved in algorithm.factories:
        raise ValueError(_FACTORY_BUILT.format(algorithm.id, resolved))
    if resolved not in algorithm.defaults:
        raise ValueError(
            f"{algorithm.id} {resolved} is built by ml_framework.forecast_models.make_forecaster"
            " from its contract parameters, not by the catalog"
        )
    # Deep: a list or dict default handed to one model must not reach the next.
    return copy.deepcopy(dict(algorithm.defaults[resolved]))


def _library_params(
    algorithm_id: str, params: Mapping[str, Any]
) -> tuple[dict[str, Any], set[str]]:
    """``params`` in the library's own names, and the names to leave to the library.

    ``max_depth=None`` asks for no depth limit: scikit-learn reads ``None`` and
    LightGBM ``-1`` that way. XGBoost and CatBoost have no unlimited depth, so
    ``None`` leaves their own default depth (the name is dropped).

    Raises:
        ValueError: CatBoost given a size under both its own and scikit-learn's name.
    """
    out = dict(params)
    drop: set[str] = set()
    if algorithm_id == "catboost":
        for sklearn_name, own in _CATBOOST_NAMES.items():
            if sklearn_name in out:
                if own in out:
                    raise ValueError(f"catboost: pass {sklearn_name} or {own}, not both")
                out[own] = out.pop(sklearn_name)
        if "depth" in out:
            if out["depth"] is None:
                del out["depth"]
                drop.add("depth")
            else:
                out["depth"] = min(int(out["depth"]), _CATBOOST_MAX_DEPTH)
    elif "max_depth" in out and out["max_depth"] is None:
        if algorithm_id == "lightgbm":
            out["max_depth"] = -1
        elif algorithm_id == "xgboost":
            del out["max_depth"]
            drop.add("max_depth")
    return out, drop


def build_estimator(
    algorithm_id: str,
    task: str,
    params: Mapping[str, Any] | None = None,
    *,
    subclass: type | None = None,
) -> Any:
    """An untrained estimator for ``algorithm_id``: the catalog defaults, then ``params``.

    This and :func:`build_pipeline` are the only places a catalog estimator is
    constructed (a test fails on any other module that does).

    Args:
        algorithm_id: A canonical id or an old spelling.
        task: The task to build the estimator for.
        params: Constructor arguments that override the defaults. CatBoost
            also takes scikit-learn's ``n_estimators`` and ``max_depth``.
        subclass: A subclass of the catalog's estimator class to build
            instead (``gtm_models``' class-balanced XGBoost, say), with the
            same defaults.

    Raises:
        ValueError: An unknown id, no defaults for that task, CatBoost sizes
            given twice, or a ``subclass`` that does not subclass the
            catalog's estimator class.
    """
    algorithm, resolved = resolve(algorithm_id, task)
    settings = defaults(algorithm.id, resolved)
    overrides, drop = _library_params(algorithm.id, params or {})
    settings.update(overrides)
    for name in drop:
        settings.pop(name, None)
    cls = estimator_class(algorithm.id, resolved)
    if subclass is not None:
        if not issubclass(subclass, cls):
            raise ValueError(
                f"{algorithm.id} {resolved}: {subclass.__name__} is not a {cls.__name__}"
            )
        cls = subclass
    return cls(**settings)


def build_pipeline(
    algorithm_id: str,
    task: str,
    steps: Sequence[tuple[str, Any]],
    params: Mapping[str, Any] | None = None,
    *,
    subclass: type | None = None,
) -> Any:
    """A scikit-learn ``Pipeline`` of ``steps`` then the :func:`build_estimator` estimator.

    The estimator is the last step, named :data:`ESTIMATOR_STEP`, so a tuned
    configuration (``estimator__max_depth``) applies unchanged. Names in
    ``params`` with a step prefix (``estimator__max_depth``, or a
    preprocessing step's) are set on the built pipeline; the rest are
    estimator constructor arguments.

    Raises:
        ValueError: As :func:`build_estimator`, or a step of ``steps`` named
            :data:`ESTIMATOR_STEP`.
    """
    from sklearn.pipeline import Pipeline

    if any(name == ESTIMATOR_STEP for name, _ in steps):
        raise ValueError(f"the {ESTIMATOR_STEP!r} step is the catalog estimator")
    given = dict(params or {})
    pipeline_params = {k: given.pop(k) for k in list(given) if "__" in k}
    estimator = build_estimator(algorithm_id, task, given, subclass=subclass)
    pipeline = Pipeline([*steps, (ESTIMATOR_STEP, estimator)])
    if pipeline_params:
        pipeline.set_params(**pipeline_params)
    return pipeline


def tuning(algorithm_id: str, task: str | None = None) -> SearchSpace | NotTuned:
    """What is tuned for ``algorithm_id``: its search space, or why there is none.

    Old spellings are accepted. Without ``task``, the algorithm's default task
    (or the one an old spelling named).

    Raises:
        ValueError: ``algorithm_id`` is not an id or old spelling for ``task``.
    """
    algorithm, resolved = resolve(algorithm_id, task)
    declared = algorithm.search_spaces[resolved]
    if isinstance(declared, NotTuned):
        return declared
    return SearchSpace(declared, prefix=PIPELINE_PREFIX)


def search_space(algorithm_id: str, task: str | None = None) -> SearchSpace:
    """The hyperparameter search space for ``algorithm_id`` (old spellings accepted).

    Names are the deployed pipeline's (``estimator__<argument>``). Without
    ``task``, the algorithm's default task (or the one an old spelling named).

    Raises:
        NotTunedError: The entry declares that it is not tuned for that task.
        ValueError: ``algorithm_id`` is not an id or old spelling for ``task``.
    """
    declared = tuning(algorithm_id, task)
    if isinstance(declared, NotTuned):
        algorithm, resolved = resolve(algorithm_id, task)
        raise NotTunedError(f"{algorithm.id} has no search space for {resolved}: {declared.reason}")
    return declared


def tuned_pairs() -> list[tuple[str, Task]]:
    """Every ``(canonical id, task)`` with a search space, in catalog order."""
    return [
        (a.id, task)
        for a in all_algorithms()
        for task in a.tasks
        if not isinstance(a.search_spaces[task], NotTuned)
    ]


def library_version(algorithm_id: str) -> str:
    """The installed version of the library behind ``algorithm_id``."""
    algorithm = resolve(algorithm_id)[0]
    for distribution in algorithm.distributions:
        try:
            return importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            continue
    raise importlib.metadata.PackageNotFoundError(algorithm.distributions[0])


def markdown_table() -> str:
    """The catalog as the Markdown table published in ``docs/guides/algorithms.md``."""
    lines = [
        "| Id | What it is | Library | Tasks | Estimators | Also read (old spellings) |",
        "|----|------------|---------|-------|------------|---------------------------|",
    ]
    for a in ALGORITHMS:
        tasks = ", ".join(a.tasks)
        estimators = ", ".join(f"`{path.split(':')[1]}`" for path in a.estimators.values())
        aliases = ", ".join(f"`{alias}`" for alias in a.aliases) or "-"
        lines.append(
            f"| `{a.id}` | {a.summary} | {a.library} | {tasks} | {estimators} | {aliases} |"
        )
    return "\n".join(lines) + "\n"


def search_space_table() -> str:
    """The search spaces as the Markdown table published in ``docs/guides/algorithms.md``."""
    lines = [
        "| Id | Task | Searched (estimator arguments; ranges are inclusive) |",
        "|----|------|-------------------------------------------------------|",
    ]
    for a in ALGORITHMS:
        for task in a.tasks:
            declared = a.search_spaces[task]
            if isinstance(declared, NotTuned):
                described = f"not tuned: {declared.reason}"
            else:
                described = SearchSpace(declared).describe()
            lines.append(f"| `{a.id}` | {task} | {described} |")
    return "\n".join(lines) + "\n"


def defaults_table() -> str:
    """The estimator defaults as the Markdown table published in ``docs/guides/algorithms.md``."""
    lines = [
        "| Id | Task | Estimator defaults (constructor arguments) |",
        "|----|------|--------------------------------------------|",
    ]
    for a in ALGORITHMS:
        for task in a.tasks:
            if task not in a.defaults:
                described = "built by `make_forecaster` from the contract's parameters"
            elif not a.defaults[task]:
                described = "the library's own"
            else:
                described = ", ".join(f"`{k}={v!r}`" for k, v in a.defaults[task].items())
            lines.append(f"| `{a.id}` | {task} | {described} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":  # pragma: no cover - prints the docs tables
    print(markdown_table())
    print(search_space_table())
    print(defaults_table(), end="")
