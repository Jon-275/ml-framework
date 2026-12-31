"""Check that a runner and its providers never share mutable parameter trees."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from ml_adapters import SnapshotStore
from ml_adapters.artifacts import ArtifactStore
from ml_adapters.control import saved_run
from ml_contracts import AlgorithmSpec, DatasetSpec, ModelContract, canonical_digest
from ml_delivery.demo import demo_model, demo_policy
from ml_delivery.forecast_demo import forecast_model, panel_spec
from ml_delivery.runner import RunResult, run_experiment
from ml_framework import algorithm_catalog as catalog
from ml_framework.algorithms import contract_overrides
from ml_framework.forecast_models import LibraryForecaster, make_forecaster
from ml_framework.model_registry import AlgorithmRegistration, register_algorithm
from ml_framework.preprocessing import make_preprocessor

MODEL = Path(__file__).resolve().parents[1] / "models/synthetic-renewal/logistic-regression.json"


@settings(max_examples=30, deadline=None)
@example(["fit"])
@example(["fit", "fit"])
@example(["fault", "fit"])
@given(st.lists(st.sampled_from(("edit", "fit", "fault", "restore")), max_size=16))
def test_sequences_keep_the_submitted_identity(actions: list[str]) -> None:
    prepared = ModelContract.model_validate_json(MODEL.read_bytes())
    prepared.algorithm.parameters["tree"] = [{"values": [1, 1.0, None, True]}]
    raw = prepared.model_dump_json()
    digest = prepared.digest()
    submitted = prepared.submitted_copy()
    for action in actions:
        if action == "restore":
            submitted = ModelContract.model_validate_json(submitted.model_dump_json())
            continue
        owner = prepared.algorithm if action == "edit" else submitted.algorithm.fit_copy()
        tree = owner.parameters["tree"]
        assert isinstance(tree, list) and isinstance(tree[0], dict)
        values = tree[0]["values"]
        assert isinstance(values, list)
        if action != "edit":
            assert owner == ModelContract.model_validate_json(raw).algorithm
        values.append(42)
        tree[0]["changed"] = True
        if action == "fault":
            owner.parameters.clear()
    assert submitted.model_dump_json() == raw and submitted.digest() == digest
    assert (prepared.digest() != digest) == ("edit" in actions)


def _editing_factory(spec: AlgorithmSpec, dataset: DatasetSpec) -> Any:
    """Build from the supplied value, then edit the same nested parameter objects."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    options = spec.parameters["options"]
    assert isinstance(options, dict) and isinstance(options["strength"], list)
    strength = options["strength"].pop()
    options["used"] = True
    return Pipeline(
        [("features", make_preprocessor(dataset)), ("estimator", LogisticRegression(C=strength))]
    )


def test_saved_model_matches_the_binding_after_a_factory_edit(
    demo_workspace: tuple[Path, dict[str, str]],
) -> None:
    root, snapshots = demo_workspace
    snapshot = snapshots["csv_snapshot"]
    manifest, _ = SnapshotStore(root / "snapshots").load(snapshot)
    definition = demo_model(manifest.spec).model_dump(mode="json")
    name = "editing-classifier"
    definition["algorithm"].update(algorithm_id=name, parameters={"options": {"strength": [0.2]}})
    model = ModelContract.model_validate_json(json.dumps(definition))
    digest = model.digest()
    policy = demo_policy()
    with pytest.deprecated_call():
        register_algorithm(AlgorithmRegistration(name, "classification", factory=_editing_factory))
    try:
        result = run_experiment(root, model, policy, snapshot, "editing")
        saved = saved_run(root / "control.sqlite", "editing")
        assert saved.binding == canonical_digest(
            {
                "model": digest,
                "policy": policy.digest(),
                "snapshot": manifest.digest(),
                "runtime": result.runtime_digest,
            }
        )
        assert RunResult.model_validate_json(saved.result_json) == result
        assert result.model_contract_digest == digest == model.digest()
        fitted = ArtifactStore(root / "artifacts").load_object_trusted(result.artifact_sha256)
        from sklearn.pipeline import Pipeline

        assert isinstance(fitted, Pipeline) and fitted.named_steps["estimator"].C == 0.2
    finally:
        catalog.unregister(name)


@pytest.mark.parametrize("accepted", [None, {"options"}])
def test_registered_estimator_cannot_retain_submission(accepted: set[str] | None) -> None:
    spec = ModelContract.model_validate_json(MODEL.read_bytes()).algorithm
    spec.parameters.clear()
    spec.parameters["options"] = [{"setting": [7]}]
    with patch.object(catalog, "parameter_names", return_value=accepted):
        settings = contract_overrides(spec, "custom", "classification", {})
    settings["options"][0]["setting"].append(9)
    assert spec.parameters == {"options": [{"setting": [7]}]}


def test_later_edits_cannot_change_deferred_forecast_lags() -> None:
    model = forecast_model(panel_spec(), algorithm="mlforecast-random-forest")
    assert model.forecast is not None
    model.algorithm.parameters["lags"] = [1, 24]
    forecaster = make_forecaster(model.algorithm, model.forecast)
    assert isinstance(forecaster, LibraryForecaster)
    lags = model.algorithm.parameters["lags"]
    assert isinstance(lags, list)
    lags.append(48)
    assert forecaster.algorithm.parameters["lags"] == [1, 24]


def test_submitted_defaults_round_trip_with_the_historical_digest() -> None:
    raw = json.loads(MODEL.read_bytes())
    for field in ("schema_version", "lifecycle", "forecast", "baseline_artifact_ref"):
        del raw[field]
    del raw["algorithm"]["parameters"]
    original = ModelContract.model_validate_json(json.dumps(raw))
    bound = original.submitted_copy()
    original.algorithm.parameters["setting"] = True
    assert bound.algorithm.parameters == {}
    assert ModelContract.model_validate_json(bound.model_dump_json()) == bound
    assert bound.digest() == "fe4da003a8be0f1b5669f33967dc282e76bbf0479e7288b253bc99db77000b22"


def test_registry_forecaster_receives_detached_overrides() -> None:
    from ml_framework.model_registry import make_model

    spec = AlgorithmSpec(
        algorithm_id="prophet",
        task="forecasting",
        implementation_version="1.5.0",
        capabilities=("forecast",),
        parameters={"changepoints": ["2026-01-01"]},
    )
    with patch.object(catalog, "build_estimator") as build:
        with pytest.raises(ValueError, match="prophet.*unavailable"):
            make_model(spec, None)
        build.assert_not_called()
    from dataclasses import replace

    supported = spec.model_copy(update={"algorithm_id": "autoets"})
    entry = replace(catalog.get("autoets"), defaults={"forecasting": {}})
    with (
        patch.object(catalog, "get", return_value=entry),
        patch("ml_framework.algorithms.check_implementation_version"),
        patch.object(catalog, "build_estimator") as build,
    ):
        make_model(supported, None)
    detached = build.call_args.args[2]
    points = detached["changepoints"]
    assert isinstance(points, list)
    points.clear()
    assert spec.parameters == {"changepoints": ["2026-01-01"]}
