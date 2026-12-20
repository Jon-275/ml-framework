"""Activation requires a matching, frozen baseline even for a winning comparison."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest
from ml_adapters import SnapshotStore
from ml_adapters.registry import ReleaseRegistry
from ml_contracts import ModelContract, RetrainingConfig
from ml_delivery.cli import main
from ml_delivery.demo import demo_model, demo_policy, prepare_demo
from ml_delivery.releases import freeze_reference, promote_run
from ml_delivery.runner import run_experiment
from ml_delivery.scheduling import Scheduler, ScheduleSpec
from ml_delivery.serving import score_active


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


def test_cli_and_scheduler_refuse_drafts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Inspection stays possible and neither entry point creates a release."""
    snapshot = prepare_demo(tmp_path, 180)["database_snapshot"]
    model = demo_model(SnapshotStore(tmp_path / "snapshots").load(snapshot)[0].spec)
    policy = demo_policy(min_events=10)
    run_experiment(tmp_path, model, policy, snapshot, "draft")
    model_file, policy_file = tmp_path / "model.json", tmp_path / "policy.json"
    model_file.write_text(model.model_dump_json())
    policy_file.write_text(policy.model_dump_json())
    args = ["--model", str(model_file), "--policy", str(policy_file), "--run-id", "draft"]
    assert main(["--workspace", str(tmp_path), "activate", *args]) == 2
    assert "frozen baseline missing" in capsys.readouterr().err
    worker = Scheduler(tmp_path)
    start = datetime(2020, 1, 1, tzinfo=UTC)
    worker.register(
        ScheduleSpec(
            schedule_id="invalid",
            model=model,
            policy=policy,
            source_snapshot=snapshot,
            starts_at=start,
            local_hour=0,
            timezone="UTC",
            retraining=RetrainingConfig(min_samples=1),
        )
    )
    [outcome] = worker.tick(start)
    assert outcome["state"] == "failed"
    assert "frozen baseline missing" in str(outcome["error"])
    assert ReleaseRegistry(tmp_path / "control.sqlite").active(model.model_id) is None
    assert main(["--workspace", str(tmp_path), "freeze-reference", *args]) == 0
    frozen = ModelContract.model_validate_json(capsys.readouterr().out)
    assert frozen.lifecycle == "development"
    assert frozen.activation_gaps() == ()


def test_wrong_digest_and_corrupt_bytes_are_blocked(tmp_path: Path) -> None:
    """A nonempty reference and an eligible score are insufficient to prove identity."""
    snapshot = prepare_demo(tmp_path, 180)["database_snapshot"]
    draft = demo_model(SnapshotStore(tmp_path / "snapshots").load(snapshot)[0].spec)
    policy = demo_policy(min_events=10)
    result = run_experiment(tmp_path, draft, policy, snapshot, "draft")
    frozen = freeze_reference(tmp_path, draft, policy, "draft")
    wrong = frozen.model_copy(update={"baseline_artifact_ref": "sha256:" + result.artifact_sha256})
    run_experiment(tmp_path, wrong, policy, snapshot, "wrong")
    with pytest.raises(ValueError, match="Frozen baseline"):
        promote_run(tmp_path, wrong, policy, "wrong")
    run_experiment(tmp_path, frozen, policy, snapshot, "correct")
    (tmp_path / "artifacts" / f"{result.baseline_sha256}.joblib").write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact bytes"):
        promote_run(tmp_path, frozen, policy, "correct")
    assert ReleaseRegistry(tmp_path / "control.sqlite").active(draft.model_id) is None


def test_interrupted_commit_and_legacy_draft(tmp_path: Path) -> None:
    """A failure before receipt insertion rolls back the pointer. Old drafts stay readable."""
    snapshot = prepare_demo(tmp_path, 180)["database_snapshot"]
    draft = demo_model(SnapshotStore(tmp_path / "snapshots").load(snapshot)[0].spec)
    policy = demo_policy(min_events=10)
    run_experiment(tmp_path, draft, policy, snapshot, "reference")
    frozen = freeze_reference(tmp_path, draft, policy, "reference")
    run_experiment(tmp_path, frozen, policy, snapshot, "valid")
    db = tmp_path / "control.sqlite"
    registry = ReleaseRegistry(db)
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TRIGGER crash BEFORE INSERT ON release_events BEGIN "
            "SELECT RAISE(ABORT,'crash'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="crash"):
        promote_run(tmp_path, frozen, policy, "valid")
    assert registry.active(frozen.model_id) is None
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM releases").fetchone() == (0,)
        conn.execute("DROP TRIGGER crash")
    receipt = promote_run(tmp_path, frozen, policy, "valid")
    assert receipt.active and receipt.candidate and receipt.activated
    assert promote_run(tmp_path, frozen, policy, "valid") == receipt
    historical = receipt.candidate.model_copy(update={"model": draft})
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE releases SET payload=?", [historical.model_dump_json()])
        conn.execute(
            "UPDATE release_events SET payload=?",
            [receipt.model_copy(update={"candidate": historical}).model_dump_json()],
        )
    assert registry.release(historical.release_id) == historical
    with pytest.raises(ValueError, match="lifecycle"):
        score_active(tmp_path, draft.model_id, snapshot, "legacy")
    assert registry.active(draft.model_id) == receipt.active
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM scoring_pins").fetchone() == (0,)


def test_raw_transition_cannot_restore_an_arbitrary_release(tmp_path: Path) -> None:
    """The registry rechecks the predecessor, even when bypassing the CLI."""
    snapshot = prepare_demo(tmp_path, 180)["database_snapshot"]
    draft = demo_model(SnapshotStore(tmp_path / "snapshots").load(snapshot)[0].spec)
    policy = demo_policy(min_events=10)
    run_experiment(tmp_path, draft, policy, snapshot, "reference")
    frozen = freeze_reference(tmp_path, draft, policy, "reference")
    run_experiment(tmp_path, frozen, policy, snapshot, "candidate")
    receipt = promote_run(tmp_path, frozen, policy, "candidate")
    assert receipt.active is not None
    registry = ReleaseRegistry(tmp_path / "control.sqlite")
    invalid = receipt.model_copy(
        update={
            "operation_id": "invalid",
            "action": "rollback",
            "candidate": None,
            "decision": None,
            "reference_evaluation": None,
            "active": receipt.active.model_copy(
                update={
                    "generation": 2,
                    "predecessor_id": receipt.active.release_id,
                }
            ),
        }
    )
    with pytest.raises(ValueError, match="current predecessor"):
        registry.apply(invalid, "binding", receipt.active)
    assert registry.active(draft.model_id) == receipt.active
    assert registry.receipt("invalid", "binding") is None


def test_caller_cannot_edit_events_to_activate_a_retained_run(tmp_path: Path) -> None:
    """Only the comparison service may submit a recomputed comparison."""
    from ml_adapters.registry import ActiveModel
    from ml_contracts import assess_candidate

    snap = prepare_demo(tmp_path, 180)["database_snapshot"]
    draft = demo_model(SnapshotStore(tmp_path / "snapshots").load(snap)[0].spec)
    policy = demo_policy(min_events=30)
    run_experiment(tmp_path, draft, policy, snap, "draft")
    model = freeze_reference(tmp_path, draft, policy, "draft")
    run_experiment(tmp_path, model, policy, snap, "candidate")
    receipt = promote_run(tmp_path, model, policy, "candidate")
    d = receipt.decision
    assert d and d.gain and d.reason == "insufficient_events"
    assert receipt.candidate and receipt.reference_evaluation
    gain = d.gain.model_copy(update={"events": 30})
    updated = assess_candidate(
        policy,
        receipt.candidate.evaluation,
        receipt.reference_evaluation,
        decided_at=d.decided_at,
        gain=gain,
    )
    assert (updated.status, updated.reason) == ("blocked", "incomparable_evidence")
    # Simulate a writer forging a favorable verdict as well as the event count.
    updated = updated.model_copy(update={"status": "eligible", "reason": "better_candidate"})
    active = ActiveModel(
        model_id=model.model_id,
        generation=1,
        release_id=receipt.candidate.release_id,
        predecessor_id=None,
    )
    forged = receipt.model_copy(
        update={"operation_id": "forged", "decision": updated, "activated": True, "active": active}
    )
    registry = ReleaseRegistry(tmp_path / "control.sqlite")
    with pytest.raises(ValueError, match="comparison service"):
        registry.apply(forged, "arbitrary", None, policy=policy)
    with pytest.raises(ValueError):
        registry.apply(
            forged.model_copy(update={"action": "other"}), "arbitrary", None, policy=policy
        )
    assert registry.active(model.model_id) is None
    assert registry.receipt("forged", "arbitrary") is None
