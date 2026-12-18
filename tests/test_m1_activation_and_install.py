"""Activation requires a matching, frozen baseline even for a winning comparison."""

from pathlib import Path

import pytest
from ml_adapters import SnapshotStore
from ml_adapters.registry import ReleaseRegistry
from ml_delivery.demo import demo_model, demo_policy, prepare_demo
from ml_delivery.releases import promote_run
from ml_delivery.runner import run_experiment


def test_winning_draft_cannot_activate(tmp_path: Path) -> None:
    """The positive control is statistically eligible but lacks authority to activate."""
    snapshot = prepare_demo(tmp_path, 180)["database_snapshot"]
    model = demo_model(SnapshotStore(tmp_path / "snapshots").load(snapshot)[0].spec)
    policy = demo_policy(min_events=10)
    result = run_experiment(tmp_path, model, policy, snapshot, "draft")
    assert result.decision.status == "eligible"
    with pytest.raises(ValueError, match="lifecycle.*frozen baseline"):
        promote_run(tmp_path, model, policy, "draft")
    assert ReleaseRegistry(tmp_path / "control.sqlite").active(model.model_id) is None
