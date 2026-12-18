"""Business-model composition without algorithm logic or data access."""

from ml_contracts import AlgorithmSpec, DatasetSpec, ModelContract, PromotionPolicy
from ml_contracts.promotion import DEFAULT_MIN_EVENTS
from ml_framework import algorithm_catalog
from ml_framework.algorithms import published_parameters

_CAPABILITIES = {
    "classification": ("predict", "predict_proba"),
    "regression": ("predict",),
    "clustering": ("cluster",),
}


def public_model(spec: DatasetSpec, algorithm: str, task: str | None = None) -> ModelContract:
    """A model contract for a catalog algorithm on a public dataset.

    ``algorithm`` is an id from :mod:`ml_framework.algorithm_catalog` or one of
    its old spellings (``random-forest-regressor`` still means the random forest
    regressor); the contract is written with the canonical id and the
    parameters the public demos published
    (:data:`ml_framework.algorithms.PUBLISHED_PARAMETERS`), so the committed
    contracts in ``models/`` and their results reproduce. ``task`` picks the
    task for an id with several (``random-forest`` is classification unless
    ``task="regression"``).

    Raises:
        ValueError: ``algorithm`` is not a scikit-learn algorithm in the catalog
            (for ``task``, when given).
    """
    import json

    try:
        entry, resolved = algorithm_catalog.resolve(algorithm, task)
    except ValueError:
        raise ValueError("unknown public-demo algorithm") from None
    if entry.library != "scikit-learn":
        raise ValueError("unknown public-demo algorithm")
    return ModelContract(
        model_id=spec.dataset_id,
        model_version="0.1.0",
        intended_use="Reproducible public-data framework demonstration.",
        prohibited_uses=("live_operational_decisions",),
        dataset=spec,
        algorithm=AlgorithmSpec.model_validate_json(
            json.dumps(
                {
                    "task": resolved,
                    "algorithm_id": entry.id,
                    "implementation_version": algorithm_catalog.library_version(entry.id),
                    "capabilities": _CAPABILITIES[resolved],
                    # The public demos' published parameters, written out.
                    "parameters": published_parameters(entry.id, resolved),
                }
            )
        ),
        promotion_policy_ref=None if resolved == "clustering" else spec.dataset_id + "-accuracy-v1",
    )


#: The promotion test sized per public model (decision D3): ``min_events`` and
#: the minimum gain, in the metric's units. Evidence (validation panel of the
#: committed snapshot): bank has 8,238 rows with 912 positives (the rarer
#: class), so 500 events leave headroom for a smaller refresh; bike has 3,476
#: rows, so 1,000; a gain of 0.005 AUC or 1 rental per hour is the smallest
#: change worth an activation. Any other model gets the contract defaults.
PUBLIC_PROMOTION_TESTS: dict[str, tuple[int, float]] = {
    "uci-bank-additional-full": (500, 0.005),
    "uci-bike-hour-calendar": (1_000, 1.0),
}


def public_policy(
    model: ModelContract,
    *,
    min_events: int | None = None,
    minimum_improvement: float | None = None,
) -> PromotionPolicy:
    """The D3 promotion policy (schema 0.2.0) of a public classifier or regressor.

    The public classifiers' probabilities are not calibrated, so they are
    compared by ROC AUC; regressors by MAE. ``min_events`` and
    ``minimum_improvement`` default to :data:`PUBLIC_PROMOTION_TESTS` for the
    committed models and to the contract's safe defaults otherwise.

    Raises:
        ValueError: the model is a clusterer.
    """
    if model.algorithm.task not in ("classification", "regression"):
        raise ValueError("clustering has diagnostics, not an automatic accuracy policy")
    sized_events, sized_gain = PUBLIC_PROMOTION_TESTS.get(model.model_id, (DEFAULT_MIN_EVENTS, 0.0))
    classification = model.algorithm.task == "classification"
    return PromotionPolicy(
        schema_version=PromotionPolicy.CURRENT_SCHEMA_VERSION,
        model_id=model.model_id,
        policy_id=model.model_id + "-accuracy-v1",
        task=model.algorithm.task,
        metric="roc_auc" if classification else "mae",
        direction="maximize" if classification else "minimize",
        calibrated=False if classification else None,
        min_events=min_events if min_events is not None else sized_events,
        minimum_improvement=(
            minimum_improvement if minimum_improvement is not None else sized_gain
        ),
    )
