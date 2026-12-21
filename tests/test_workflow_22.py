"""Preview, validate and construct classifiers from the same catalog descriptor."""

import json
from importlib import metadata
from pathlib import Path

import pytest
from ml_contracts.workflow import FitModel
from ml_delivery.workflow_spec import resolve
from ml_framework import algorithm_catalog as catalog

DRAFT = Path(__file__).parent / "fixtures/workflow/renewal.json"


def test_c05(monkeypatch: pytest.MonkeyPatch) -> None:
    """Switch by file only and reject ambiguous aliases or missing extras before import."""
    from ml_framework.algorithm_catalog import resolve_plan

    draft = json.loads(DRAFT.read_bytes())
    logistic = resolve(draft).spec().model
    assert isinstance(logistic, FitModel)
    first = resolve_plan(logistic)
    assert first.algorithm == "logistic-regression"
    assert first.capabilities == ("predict", "predict_proba")
    draft["model"].update(
        algorithm="sklearn.random-forest",
        parameters={"n_estimators": 15, "random_state": 42, "n_jobs": 1},
    )
    run = resolve(json.dumps(draft).encode(), kind="json")
    forest = run.spec().model
    assert isinstance(forest, FitModel)
    second = resolve_plan(forest)
    assert second.algorithm == "random-forest"
    assert second.parameters == run.parameters
    assert dict(second.parameters)["max_depth"] == 6
    assert first.fingerprint != second.fingerprint
    assert type(first.build()) is not type(second.build())
    assert second.build().get_params()["n_estimators"] == 15

    def denied(*args: object) -> None:
        """A rejected plan must never touch a provider."""
        raise AssertionError("unexpected provider load")

    monkeypatch.setattr(catalog, "_load_class", denied)
    with pytest.raises(ValueError, match="conflict"):
        resolve_plan(forest, inventory=(*catalog.ALGORITHMS, catalog.get("random-forest")))
    for edit in (
        {"algorithm": "sklearn.random-forest-regressor"},
        {"provider": "other"},
        {"algorithm": "other"},
        {"algorithm": "logistic-regression"},
    ):
        with pytest.raises(ValueError):
            resolve_plan(forest.model_copy(update=edit))

    def missing(name: str) -> str:
        """Simulate a removed dependency even if a previous request built successfully."""
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "version", missing)
    assert resolve(draft).readiness == "missing"
    with pytest.raises(ValueError, match="MISSING_DEPENDENCY"):
        resolve_plan(forest)
    with pytest.raises(ValueError, match="MISSING_DEPENDENCY"):
        second.build()
