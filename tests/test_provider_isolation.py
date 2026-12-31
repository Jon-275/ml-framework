"""Historical names remain readable without allowing an unsafe runtime."""

import tomllib
from pathlib import Path
from unittest.mock import patch

import pytest
from ml_framework import algorithm_catalog as catalog


@pytest.mark.parametrize(
    ("name", "task", "provider"),
    [
        ("lightgbm.lgbm-classifier", "classification", "lightgbm"),
        ("lightgbm.lgbm-regressor", "regression", "lightgbm"),
        ("catboost.catboost-classifier", "classification", "catboost"),
        ("catboost.catboost-regressor", "regression", "catboost"),
        ("prophet.prophet", "forecasting", "prophet"),
    ],
)
def test_historical_provider(name: str, task: str, provider: str) -> None:
    """A local install must never change the execution policy."""
    assert catalog.canonical_id(name, task) == provider
    assert provider not in catalog.algorithm_ids()
    for spelling in (provider, name):
        with patch("importlib.import_module", side_effect=AssertionError("provider import")):
            with pytest.raises(ValueError, match=f"{provider}.*unavailable"):
                catalog.build_estimator(spelling, task)
            with pytest.raises(ValueError, match=f"{provider}.*unavailable"):
                catalog.library_version(spelling)


def test_locked_provider_closure() -> None:
    """Check all extras, including packages only used by other platforms."""
    lock = tomllib.loads((Path(__file__).parents[1] / "uv.lock").read_text())
    assert not {"pillow", "lightgbm", "catboost", "prophet"} & {
        package["name"] for package in lock["package"]
    }


def test_provider_checks_precede_load_and_state_changes(tmp_path: Path) -> None:
    """Refuse a blocked candidate, incumbent and rollback target before use."""
    import json
    import sqlite3
    from unittest.mock import Mock

    from ml_adapters import SnapshotStore
    from ml_adapters.artifacts import ArtifactStore
    from ml_adapters.registry import ReleaseRegistry
    from ml_contracts import ModelContract
    from ml_delivery.demo import demo_model, demo_policy, prepare_demo
    from ml_delivery.releases import _verified_run, freeze_reference, promote_run, rollback
    from ml_delivery.runner import run_experiment
    from ml_delivery.serving import score_active
    from ml_framework.training import score_binary

    root = tmp_path
    snap = prepare_demo(root, 180)["database_snapshot"]
    manifest, frame = SnapshotStore(root / "snapshots").load(snap)
    draft = demo_model(manifest.spec)
    policy = demo_policy(min_events=10)
    run_experiment(root, draft, policy, snap, "reference")
    model = freeze_reference(root, draft, policy, "reference")
    run_experiment(root, model, policy, snap, "classifier")
    assert promote_run(root, model, policy, "classifier").activated
    reg = ReleaseRegistry(root / "control.sqlite")
    active = reg.active(model.model_id)
    assert active is not None
    original = reg.authorized_release(model.model_id, active.release_id)
    data = model.model_dump(mode="json")
    data["algorithm"].update(
        algorithm_id="catboost.catboost-classifier", implementation_version="1.2.10", parameters={}
    )
    blocked = ModelContract.model_validate_json(json.dumps(data))
    fake = original.model_copy(update={"model": blocked})
    denied = "catboost is unavailable"
    predictor = Mock()
    with pytest.raises(ValueError, match=denied):
        score_binary(predictor, frame, blocked)
    assert not predictor.method_calls
    with pytest.raises(ValueError, match=denied):
        _verified_run(root, blocked, policy, "missing")
    with patch.object(ReleaseRegistry, "authorized_release", return_value=fake):
        with patch.object(
            ArtifactStore, "load_object_trusted", side_effect=AssertionError
        ) as loader:
            with pytest.raises(ValueError, match=denied):
                score_active(root, model.model_id, snap, "retry")
            prior = active.model_copy(update={"predecessor_id": "a" * 64})
            with (
                patch.object(ReleaseRegistry, "active", return_value=prior),
                pytest.raises(ValueError, match=denied),
            ):
                rollback(root, model.model_id, "restore")
            loader.assert_not_called()
        with pytest.raises(ValueError, match=denied):
            promote_run(root, model, policy, "classifier", operation_id="next")
    with sqlite3.connect(root / "control.sqlite") as conn:
        assert conn.execute(
            "SELECT count(*) FROM scoring_pins WHERE run_id='retry'"
        ).fetchone() == (0,)
    assert reg.active(model.model_id) == active
    assert score_active(root, model.model_id, snap, "retry") == score_active(
        root, model.model_id, snap, "retry"
    )


def test_no_regression_prediction_for_blocked_contract() -> None:
    """Direct Python callers get the same policy as the scoring service."""
    import json
    from unittest.mock import Mock

    from ml_contracts import ModelContract
    from ml_delivery.demo import demo_model, synthetic_dataset
    from ml_framework.tabular import score_regression

    spec, frame = synthetic_dataset(180)
    data = demo_model(spec).model_dump(mode="json")
    data["algorithm"].update(
        algorithm_id="lightgbm",
        implementation_version="4.7.0",
        parameters={},
        task="regression",
        capabilities=["predict"],
    )
    model = ModelContract.model_validate_json(json.dumps(data))
    predictor = Mock()
    with pytest.raises(ValueError, match="lightgbm is unavailable"):
        score_regression(predictor, frame, model)
    assert not predictor.method_calls
