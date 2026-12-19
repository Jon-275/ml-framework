"""Plug-in algorithms and one entry point for building a model from a contract.

A thin layer over :mod:`ml_framework.algorithm_catalog`, kept so code written
against the earlier registry keeps working. It holds no estimators and no
defaults of its own:

- :func:`register_algorithm` adds an entry to the catalog at runtime, one per
  (id, task): the same id may be registered for several tasks. An entry names
  its estimator class and declares its defaults (``estimator=``), and is then
  built like every other catalog entry (``build_estimator`` /
  ``build_pipeline``, the contract factories, the GTM builders). An id
  already in the catalog for that task is refused.
- The earlier form, ``factory=`` with ``capabilities=``, still works and is
  deprecated: the factory is stored as the catalog entry's builder, so the
  catalog calls it (``build_with_factory``) and checks that what it returns
  fits the task.
- :func:`make_model` builds the model an ``AlgorithmSpec`` names for its task,
  through the contract factories (Prophet through the catalog).
- :func:`get_registry` and :class:`AlgorithmRegistry` are deprecated views over
  the catalog, for code that used the registry object.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from ml_contracts import AlgorithmSpec, DatasetSpec

from . import algorithm_catalog
from .algorithm_catalog import Algorithm, NotTuned, Task
from .provider_identity import ProviderIdentity

#: The capabilities a contract of each task declares (the old registry's default).
_CAPABILITIES: dict[str, tuple[str, ...]] = {
    "classification": ("predict", "predict_proba"),
    "regression": ("predict",),
    "clustering": ("cluster",),
    "forecasting": ("forecast",),
}
#: The classes each plug-in's models may hold, by (id, task).
_ARTIFACT_CLASSES: dict[tuple[str, str], frozenset[type]] = {}
#: The capabilities each plug-in was registered with, as the view returns them.
_CAPABILITIES_REGISTERED: dict[tuple[str, str], tuple[str, ...]] = {}
#: The capability every model of a task must have.
_REQUIRED = {
    "classification": "predict",
    "regression": "predict",
    "clustering": "cluster",
    "forecasting": "forecast",
}
_FACTORY_DEPRECATED = (
    "AlgorithmRegistration(factory=...) is deprecated: pass estimator='module:Class' and"
    " its defaults, so the catalog builds the estimator. factory= is deprecated and will"
    " be removed in a later release."
)
_REGISTRY_DEPRECATED = (
    "{} is deprecated: use ml_framework.algorithm_catalog (algorithm_ids, get) and"
    " ml_framework.model_registry.make_model."
)


@dataclass(frozen=True)
class AlgorithmRegistration:
    """A plug-in algorithm for one task, as :func:`register_algorithm` takes it.

    The first five fields keep the earlier registry's order, so positional
    calls written for it still work.

    Attributes:
        algorithm_id: The canonical id (lower-case words joined by hyphens).
        task: The task the model is for.
        factory: Deprecated. A callable ``(AlgorithmSpec, DatasetSpec) ->
            model`` that builds the whole model; the catalog calls it and
            checks the result fits the task. Give ``estimator`` instead.
        param_class: Kept from the earlier registry, which stored it without
            using it; a factory validates its own parameters, as before.
        capabilities: The capabilities a contract for this entry declares
            (default: the task's). They must include the task's own
            (``predict``, ``cluster`` or ``forecast``).
        artifact_classes: The classes a model this entry builds holds (its
            estimator and any helper objects). A registry artifact may contain
            them: the allow-list unpickler (``gtm_models.model_unpickler``)
            rebuilds exactly these classes for a plug-in whose library the
            built-in catalog does not name. An ``estimator=`` entry's own
            class is included without being listed.
        estimator: ``"module:Class"`` of a scikit-learn style estimator
            (``get_params`` / ``set_params``). Exactly one of ``factory`` and
            ``estimator`` is given.
        defaults: The estimator's constructor arguments; a contract's
            ``parameters`` override them. JSON values only (they bind the run
            identity), so a callable or an object is refused.
        distributions: The installed distributions that provide the model;
            the first one found is the version a contract records.
        summary: A short description.
        tuning: Why the entry is not tuned (no tuner searches a plug-in unless
            it is added to the built-in catalog with a search space).

    Raises:
        ValueError: Neither or both of ``factory`` and ``estimator``, or
            capabilities without the task's own.
    """

    algorithm_id: str
    task: Task
    factory: Callable[[Any, Any], Any] | None = None
    param_class: type | None = None
    capabilities: tuple[str, ...] | None = None
    artifact_classes: tuple[type, ...] = ()
    estimator: str | None = None
    defaults: Mapping[str, Any] = field(default_factory=dict)
    distributions: tuple[str, ...] = ("scikit-learn",)
    summary: str = "Registered at runtime"
    tuning: NotTuned = NotTuned("A plug-in registered at runtime; no tuner searches it.")

    def __post_init__(self) -> None:
        """Exactly one builder, and capabilities that fit the task."""
        if (self.factory is None) == (self.estimator is None):
            raise ValueError(
                f"{self.algorithm_id}: give factory= or estimator=, not both"
                if self.factory is not None
                else f"{self.algorithm_id}: give factory= or estimator="
            )
        if self.capabilities is not None and _REQUIRED[self.task] not in self.capabilities:
            raise ValueError(
                f"{self.algorithm_id}: a {self.task} entry needs capability {_REQUIRED[self.task]}"
            )

    def to_algorithm(self) -> Algorithm:
        """The catalog entry this registration adds.

        A factory's entry names the factory itself (``module:qualname``) as
        its estimator, so a direct call to it elsewhere is building outside
        the catalog.

        Raises:
            ValueError: ``estimator`` is not ``"module:Class"``, or the id is
                not lower-case words joined by hyphens.
        """
        words = self.algorithm_id.split("-")
        if not all(w and w.isalnum() and w == w.lower() for w in words):
            raise ValueError(
                f"algorithm id must be lower-case words joined by hyphens: {self.algorithm_id!r}"
            )
        if self.factory is not None:
            # A factory defined outside a module (exec'd code) has no __module__.
            owner = getattr(self.factory, "__module__", None) or "__main__"
            name = getattr(self.factory, "__qualname__", type(self.factory).__qualname__)
            path = f"{owner}:{name}"
            return Algorithm(
                id=self.algorithm_id,
                library=self.distributions[0],
                module=owner.partition(".")[0],
                distributions=self.distributions,
                estimators={self.task: path},
                summary=self.summary,
                search_spaces={self.task: self.tuning},
                defaults={},
                factories={self.task: self.factory},
            )
        assert self.estimator is not None
        module, sep, name = self.estimator.partition(":")
        if not (module and sep and name):
            raise ValueError(f"estimator must be 'module:Class', not {self.estimator!r}")
        return Algorithm(
            id=self.algorithm_id,
            library=self.distributions[0],
            module=module.partition(".")[0],
            distributions=self.distributions,
            estimators={self.task: self.estimator},
            summary=self.summary,
            search_spaces={self.task: self.tuning},
            defaults={self.task: dict(self.defaults)},
        )


def register_algorithm(entry: AlgorithmRegistration) -> None:
    """Add ``entry`` to :mod:`ml_framework.algorithm_catalog` for this process.

    Warns (``DeprecationWarning``) when ``entry`` gives ``factory=``.

    Raises:
        ValueError: The id is already in the catalog for that task, or
            ``entry`` is invalid.
        ImportError, AttributeError: ``estimator`` names a module or class
            that cannot be imported; nothing stays registered.
    """
    if entry.factory is not None:
        warnings.warn(_FACTORY_DEPRECATED, DeprecationWarning, stacklevel=2)
    _register_algorithm(entry, None)


def _register_algorithm(entry: AlgorithmRegistration, identity: ProviderIdentity | None) -> None:
    """Publish the class permissions with the matching registered identity."""
    declared = frozenset(entry.artifact_classes)
    key = (entry.algorithm_id, entry.task)

    def publish(classes: frozenset[type]) -> None:
        """Publish only the classes validated for this registration."""
        try:
            _ARTIFACT_CLASSES[key] = declared | classes
            if entry.capabilities is not None:
                _CAPABILITIES_REGISTERED[key] = entry.capabilities
        except BaseException:
            _ARTIFACT_CLASSES.pop(key, None)
            _CAPABILITIES_REGISTERED.pop(key, None)
            raise

    algorithm_catalog._register(entry.to_algorithm(), publish, identity)


def unregister_algorithm(algorithm_id: str, task: str | None = None) -> None:
    """Remove an algorithm :func:`register_algorithm` added (or only its ``task``).

    Raises:
        KeyError: ``algorithm_id`` was not registered at runtime (for ``task``).
    """
    algorithm_catalog.unregister(algorithm_id, task)


def _forget(algorithm_id: str, tasks: tuple[str, ...]) -> None:
    """Drop what this layer keeps about a registration the catalog removed."""
    for table in (_CAPABILITIES_REGISTERED, _ARTIFACT_CLASSES):
        for task in tasks:
            table.pop((algorithm_id, task), None)


# However an entry leaves the catalog, its allow-listed classes go with it.
algorithm_catalog.on_unregister(_forget)


def artifact_classes() -> frozenset[type]:
    """Every class a registered plug-in declares its models may hold.

    What the allow-list unpickler rebuilds beyond the built-in catalog's
    libraries (``gtm_models.model_unpickler``).
    """
    # Only entries still in the catalog (one may be removed with
    # algorithm_catalog.unregister, which does not know this table).
    with algorithm_catalog._REGISTRY_LOCK:
        return frozenset(cls for classes in _ARTIFACT_CLASSES.values() for cls in classes)


def list_algorithms(task: str | None = None) -> list[str]:
    """Every catalog id (built-in and registered), optionally only those for ``task``."""
    return list(algorithm_catalog.algorithm_ids(task))


def make_model(spec: AlgorithmSpec, dataset: DatasetSpec | None) -> Any:
    """Build the untrained model ``spec`` names, for its task.

    Classification, regression and clustering go through the contract
    factories (the dataset's preprocessor, then the catalog estimator with the
    contract's parameters over its defaults; or the registered factory). For
    forecasting, Prophet is built by the catalog (``dataset`` is not used);
    the other forecasters need a forecast contract: use
    :func:`ml_framework.forecast_models.make_forecaster`.

    Raises:
        ValueError: An unknown id, a contract that does not check out, or a
            forecaster other than Prophet.
        TypeError: A registered factory returned a model the task cannot use.
    """
    if spec.task == "forecasting":
        algorithm_id = algorithm_catalog.resolve(spec.algorithm_id, "forecasting")[0].id
        from .algorithms import check_implementation_version

        if algorithm_catalog.has_factory(algorithm_id, "forecasting"):
            check_implementation_version(spec, algorithm_id)
            return algorithm_catalog.build_with_factory(algorithm_id, "forecasting", spec, dataset)
        # Prophet and any registered forecaster declare their defaults, so the
        # catalog builds them; the other built-in forecasters need a forecast
        # contract and are make_forecaster's.
        if "forecasting" not in algorithm_catalog.get(algorithm_id).defaults:
            raise ValueError(
                f"{algorithm_id} is built by ml_framework.forecast_models.make_forecaster"
            )
        check_implementation_version(spec, algorithm_id)
        return algorithm_catalog.build_estimator(
            algorithm_id, "forecasting", spec.fit_copy().parameters
        )
    algorithm_id = algorithm_catalog.resolve(spec.algorithm_id, spec.task)[0].id
    if algorithm_catalog.has_factory(algorithm_id, spec.task):
        # As the old registry did: call the factory for whatever capabilities
        # the contract declares (a label-only classifier included), checked
        # against them; the contract factories' stricter checks are training's.
        from .algorithms import check_implementation_version

        check_implementation_version(spec, algorithm_id)
        return algorithm_catalog.build_with_factory(algorithm_id, spec.task, spec, dataset)
    if dataset is None:
        raise ValueError(f"a {spec.task} model needs its dataset contract")
    if spec.task == "classification":
        from .algorithms import make_classifier

        return make_classifier(spec, dataset)
    from .tabular import make_clusterer, make_regressor

    if spec.task == "regression":
        return make_regressor(spec, dataset)
    return make_clusterer(spec, dataset)


def _build_through_catalog(spec: AlgorithmSpec, dataset: DatasetSpec | None) -> Any:
    """The old registry's ``entry.factory(spec, dataset)``: build through the catalog."""
    return make_model(spec, dataset)


def _runtime_algorithms() -> tuple[Algorithm, ...]:
    """The catalog entries registered at runtime."""
    return algorithm_catalog.all_algorithms()[len(algorithm_catalog.ALGORITHMS) :]


def _registration(algorithm: Algorithm, task: Task) -> AlgorithmRegistration:
    """The catalog entry for ``task`` as the old registry described it.

    Every entry has a callable ``factory``, as before: a registered factory
    itself, or an adapter that builds through the catalog (:func:`make_model`).
    """
    return AlgorithmRegistration(
        algorithm_id=algorithm.id,
        task=task,
        factory=algorithm.factories.get(task, _build_through_catalog),
        capabilities=_CAPABILITIES_REGISTERED.get((algorithm.id, task), _CAPABILITIES[task]),
        distributions=algorithm.distributions,
        summary=algorithm.summary,
    )


class AlgorithmRegistry:
    """Deprecated: the earlier registry object, now a view over the catalog.

    Every instance reads and writes the one catalog: :meth:`register` is
    :func:`register_algorithm`, :meth:`get` looks an entry up,
    :meth:`list_algorithms` lists catalog ids and :meth:`create` is
    :func:`make_model`.
    """

    def __init__(self, *, _warn: bool = True) -> None:
        """Warn that the registry object is deprecated (``get_registry`` warns itself)."""
        if _warn:
            warnings.warn(
                _REGISTRY_DEPRECATED.format("AlgorithmRegistry"), DeprecationWarning, stacklevel=2
            )

    def register(self, entry: AlgorithmRegistration) -> None:
        """Add ``entry`` to the catalog (see :func:`register_algorithm`)."""
        register_algorithm(entry)

    def unregister(self, algorithm_id: str, task: str) -> None:
        """Remove the plug-in ``algorithm_id`` for ``task`` (none registered: no change)."""
        canonical = algorithm_catalog.canonical_id(algorithm_id, task)
        if canonical is None or canonical not in [a.id for a in _runtime_algorithms()]:
            return
        unregister_algorithm(canonical, task)

    def artifact_classes(self) -> frozenset[type]:
        """Every class a registered plug-in declares its models may hold."""
        return artifact_classes()

    def get(self, algorithm_id: str, task: str | None = None) -> AlgorithmRegistration | None:
        """The entry for ``algorithm_id`` (an id or old spelling) and ``task``, or ``None``.

        Without ``task``: the task an old spelling names, else the entry's only
        task, else the default task of a built-in entry; ``None`` for an id
        registered at runtime for several tasks (pass the task).
        """
        if task is None:
            canonical = algorithm_catalog.canonical_id(algorithm_id)
            if canonical is None:
                return None
            algorithm = algorithm_catalog.get(canonical)
            implied = algorithm_catalog.implied_task(algorithm_id)
            if implied is None and len(algorithm.tasks) > 1:
                if algorithm not in algorithm_catalog.ALGORITHMS:
                    return None
            return _registration(algorithm, implied or algorithm.tasks[0])
        found = algorithm_catalog.canonical_id(algorithm_id, task)
        if found is None:
            return None
        algorithm, resolved = algorithm_catalog.resolve(found, task)
        return _registration(algorithm, resolved)

    def list_algorithms(self, task: str | None = None) -> list[str]:
        """Catalog ids (each once), optionally only those for ``task``."""
        return list_algorithms(task)

    def create(self, spec: AlgorithmSpec, dataset: DatasetSpec | None) -> Any:
        """Build the model ``spec`` names (see :func:`make_model`)."""
        return make_model(spec, dataset)


def get_registry() -> AlgorithmRegistry:
    """Deprecated: the registry object, a view over the catalog."""
    warnings.warn(_REGISTRY_DEPRECATED.format("get_registry()"), DeprecationWarning, stacklevel=2)
    return AlgorithmRegistry(_warn=False)
