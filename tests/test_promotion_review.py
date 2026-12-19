"""A comparison can propose a release but only the fenced transaction may record it."""

from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from ml_adapters import SnapshotStore
from ml_adapters.registry import ReleaseRegistry, ReservedReview
from ml_contracts import PromotionPolicy, assess_candidate
from ml_delivery import releases
from ml_delivery.demo import demo_model, demo_policy, synthetic_dataset
from ml_delivery.public_data import freeze_public
from ml_delivery.runner import run_experiment


@pytest.mark.parametrize("reason", ["policy_outdated", "policy_disabled", "insufficient_events"])
def test_ineligible_review_never_accesses_reserved_rows(
    demo_workspace: tuple[Path, dict[str, str]], reason: str
) -> None:
    """Retain legacy and disabled policy decisions and never open the holdout."""
    root, snapshots = demo_workspace
    snapshot = snapshots["database_snapshot"]
    model = demo_model(SnapshotStore(root / "snapshots").load(snapshot)[0].spec)
    policy = demo_policy(100)
    if reason == "policy_outdated":
        policy = PromotionPolicy(
            policy_id=policy.policy_id,
            model_id=model.model_id,
            task="classification",
            metric="average_precision",
            direction="maximize",
        )
    if reason == "policy_disabled":
        policy = policy.model_copy(update={"mode": "disabled"})
    run_experiment(root, model, policy, snapshot, "draft")
    model = releases.freeze_reference(root, model, policy, "draft").model_copy(
        update={"lifecycle": "active"}
    )
    original = run_experiment(root, model, policy, snapshot, "candidate")
    with patch.object(releases, "_reserved_review", side_effect=AssertionError):
        receipt = releases.promote_run(root, model, policy, "candidate")
    assert receipt.decision and receipt.candidate and receipt.reference_evaluation
    assert receipt.decision.reason == original.decision.reason == reason
    assert not receipt.activated and receipt.holdout is None and receipt.active is None
    assert receipt.decision == assess_candidate(
        policy,
        receipt.candidate.evaluation,
        receipt.reference_evaluation,
        decided_at=receipt.decision.decided_at,
        gain=receipt.decision.gain,
    )
    registry = ReleaseRegistry(root / "control.sqlite")
    with registry.journal._connect() as db:
        assert (
            db.execute("SELECT name FROM sqlite_schema WHERE name='reserved_claims'").fetchone()
            is None
        )


@settings(deadline=None, max_examples=4)
@example(["validation", "reserved", "commit"])
@given(st.lists(st.sampled_from(("validation", "reserved", "commit")), min_size=1, max_size=3))
def test_review_is_not_authority(steps: list[str]) -> None:
    """Reopen after each interrupted review and retry one complete operation."""
    with TemporaryDirectory() as folder:
        root = Path(folder)
        spec, frame = synthetic_dataset(300)
        frame["renewed"] = (frame["usage"] > 0).astype("int64")
        snap = freeze_public(root, spec, frame, {}, datetime(2022, 1, 1, tzinfo=UTC))[
            "csv_snapshot"
        ]
        draft = demo_model(spec)
        policy = demo_policy(10).model_copy(update={"bootstrap_resamples": 200})
        run_experiment(root, draft, policy, snap, "draft")
        active = releases.freeze_reference(root, draft, policy, "draft").model_copy(
            update={"lifecycle": "active"}
        )
        run_experiment(root, active, policy, snap, "fit")
        registry = ReleaseRegistry(root / "control.sqlite")

        def state() -> list[str]:
            """Compare every table after reopening the journal."""
            with registry.journal._connect() as db:
                return list(db.iterdump())

        before = state()
        for step in steps:
            target = {
                "validation": "ml_delivery.releases._validation_evidence",
                "reserved": "ml_delivery.releases._reserved_evidence",
                "commit": "ml_adapters.registry.ReleaseRegistry._commit",
            }[step]
            with patch(target, side_effect=InterruptedError) as stop:
                with pytest.raises(InterruptedError):
                    releases.promote_run(root, active, policy, "fit")
            assert state() == before
            if step == "commit":
                proposal, binding, current = stop.call_args.args
                assert proposal.activated and isinstance(proposal.holdout, ReservedReview)
                assert len(stop.call_args.kwargs["claims"]) == 60
                with pytest.raises(ValueError, match="comparison service"):
                    registry.apply(proposal, binding, current, policy=policy)
                assert state() == before
        receipt = releases.promote_run(root, active, policy, "fit")
        assert receipt.active and receipt.active.generation == 1
        assert receipt.decision and receipt.decision.reason == "better_candidate"
        assert isinstance(receipt.holdout, ReservedReview)
        assert receipt.holdout.decision.reason == "better_candidate"
        committed = state()
        with patch.object(releases, "_review_promotion", side_effect=AssertionError):
            assert releases.promote_run(root, active, policy, "fit") == receipt
        assert state() == committed
