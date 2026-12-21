"""Expand a renewal draft without side effects or changes to legacy interpretation."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from ml_contracts.workflow import WorkflowSpec
from ml_delivery.intake import init_decision, load_decision

DRAFT = Path(__file__).parent / "fixtures/workflow/renewal.json"


def _spec(**settings: dict[str, Any]) -> WorkflowSpec:
    """Apply the declared example differences before validating through the JSON boundary."""
    data = json.loads(DRAFT.read_bytes())
    for key, changes in settings.items():
        data[key].update(changes)
    return WorkflowSpec.model_validate_json(json.dumps(data))


def test_renewal_contracts(tmp_path: Path) -> None:
    """Use the original six files as an independent oracle for this in-memory draft."""
    from ml_delivery.workflow_expansion import expand

    folder = tmp_path / "legacy"
    init_decision(folder, rows=1500)
    original = load_decision(folder)
    assert len(list(folder.rglob("*.json"))) == 6
    draft = expand(_spec())
    assert draft.mapping.digest() == original.mapping.digest()
    assert draft.output.digest() == original.output.digest()
    assert draft.models[0].digest() == original.models[0].digest()
    assert draft.policies[0].digest() == original.policies[0].digest()
    assert original.decision.users == "Analysts"
    assert (
        draft.decision.digest()
        == original.decision.model_copy(update={"users": "internal"}).digest()
    )
    assert (
        draft.operations.digest()
        == original.operations.model_copy(
            update={"model_owner": "analyst", "reviewer": "reviewer"}
        ).digest()
    )
    assert draft.operations.gaps()
    assert draft.models[0].lifecycle == "draft" and draft.models[0].activation_gaps()


def test_estimator_and_policy() -> None:
    """Changing the estimator does not silently change the split, policy or alias."""
    from ml_delivery.workflow_expansion import expand

    first = expand(_spec())
    alias = expand(_spec(model={"algorithm": "logistic_regression"}))
    assert alias.models[0].algorithm.algorithm_id == "logistic_regression"
    assert alias.models[0].digest() != first.models[0].digest()
    params = {"n_estimators": 100, "random_state": 42, "n_jobs": 1}
    forest = expand(_spec(model={"algorithm": "random-forest", "parameters": params}))
    assert forest.mapping == first.mapping
    assert forest.policies == first.policies
    assert forest.models[0].algorithm.parameters == params
    assert forest.models[0].algorithm.algorithm_id == "random-forest"
    probability = expand(
        _spec(
            calibration=dict(
                mode="isotonic-clip-v1",
                partition="development_tail",
                rows=200,
                minimum_per_class=20,
            ),
            evaluation=dict(
                policy="probability", primary="brier", direction="minimize", secondary=["roc_auc"]
            ),
        )
    )
    (policy,) = probability.policies
    assert policy.calibrated and policy.metric == "brier" and policy.direction == "minimize"
    assert probability.models[0].promotion_policy_ref == policy.policy_id == "probability"


def test_extensions_stay_in_the_parent() -> None:
    """The same draft contracts can have distinct schedules and selection instructions."""
    from ml_delivery.workflow_expansion import expand

    fixed = _spec()
    scheduled = _spec(
        execution={
            "schedule": dict(
                timezone="America/Los_Angeles",
                local_time="06:00",
                frequency="daily",
                input_cutoff="scheduled_instant",
                missed="skip_recorded",
            )
        }
    )
    tuned = _spec(
        tuning=dict(
            mode="grid",
            space={"C": [0.1, 1.0, 10.0]},
            folds=3,
            strategy="forward",
            objective="roc_auc",
            aggregation="equal_fold_mean",
            blocks="equal_expanding",
            seed=42,
            trials=3,
            timeout_seconds=90,
            tie="first_declared",
            stop="complete_or_block",
        )
    )
    assert len({fixed.digest(), scheduled.digest(), tuned.digest()}) == 3
    expected = expand(fixed)
    for spec in (scheduled, tuned):
        before = spec.digest()
        result = expand(spec)
        assert result == expected
        result.models[0].algorithm.parameters["max_iter"] = 1
        assert expand(spec) == expected and spec.digest() == before


def test_boundaries() -> None:
    """Forward declared values exactly and reject incompatible expansions before reading data."""
    from ml_delivery.workflow_expansion import expand

    draft = expand(
        _spec(
            purpose={"horizon_hours": 48},
            split=dict(seed=17, validation_fraction=0.15, audit_fraction=0.3),
            evaluation=dict(
                min_rows=19,
                minimum_improvement=0.03,
                min_events=12,
                bootstrap_resamples=500,
                alpha=0.1,
            ),
        )
    )
    assert draft.mapping.horizon_days == draft.decision.horizon_days == 2
    split = draft.mapping.dataset.split
    assert split.label_horizon == 2 and split.seed == 17
    assert split.validation_fraction == 0.15 and split.test_fraction == 0.3
    (policy,) = draft.policies
    assert policy.minimum_rows == 19 and policy.minimum_improvement == 0.03
    assert (policy.min_events, policy.bootstrap_resamples, policy.alpha) == (12, 500, 0.1)
    for invalid in (
        _spec(purpose={"horizon_hours": 25}),
        _spec(model={"algorithm": "random-forest"}),
        _spec(model={"algorithm": "custom-provider"}),
    ):
        with pytest.raises(ValueError):
            expand(invalid)


def test_no_execution_or_io(tmp_path: Path) -> None:
    """Deny estimator imports in a fresh interpreter and filesystem effects during expansion."""
    probe = """
import sys
from ml_contracts.workflow import WorkflowSpec
spec = WorkflowSpec.model_validate_json(sys.stdin.buffer.read())
def guard(event, args):
    if event == "import" and args[0].split(".")[0] in {
        "sklearn", "statsforecast", "xgboost", "lightgbm", "catboost"
    }:
        raise AssertionError("estimator import")
    if event in ("open", "os.mkdir", "os.remove", "os.rename", "subprocess.Popen") and sealed:
        raise AssertionError(event)
sealed = False
sys.addaudithook(guard)
from ml_delivery.workflow_expansion import expand
sealed = True
assert expand(spec).models[0].lifecycle == "draft"
"""
    subprocess.run(
        [sys.executable, "-BI", "-c", probe],
        cwd=tmp_path,
        check=True,
        input=DRAFT.read_bytes(),
        timeout=60,
    )
    assert not list(tmp_path.iterdir())


def test_legacy_failure_order(tmp_path: Path) -> None:
    """Fail the horizon before opening a missing model, then the first pair before the next."""
    folder = tmp_path / "legacy"
    init_decision(folder)
    decision = folder / "decision.json"
    data = json.loads(decision.read_bytes())
    data.update(horizon_days=2, model_ids=["missing"])
    decision.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="decision horizon or output key"):
        load_decision(folder)
    data.update(horizon_days=1, model_ids=["renewal", "missing"])
    decision.write_text(json.dumps(data))
    path = folder / "policies/renewal.json"
    path.write_text(json.dumps({**json.loads(path.read_bytes()), "policy_id": "other"}))
    with pytest.raises(ValueError, match="model, dataset and policy"):
        load_decision(folder)
