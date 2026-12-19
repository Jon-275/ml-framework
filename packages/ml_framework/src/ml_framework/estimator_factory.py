"""Build from the single catalog at call time, including any registered plugins."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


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
    from .algorithm_catalog import _library_params, defaults, estimator_class, resolve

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
    from .algorithm_catalog import ESTIMATOR_STEP, _installed_version, library_version, resolve

    resolve(algorithm_id, task)
    library_version(algorithm_id)
    _installed_version(("scikit-learn",))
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
