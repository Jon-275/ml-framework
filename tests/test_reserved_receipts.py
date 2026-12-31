"""Unexpected holdouts are bad inputs, even when the reserved ledger does not exist."""

import json
from pathlib import Path

import pytest
from ml_adapters.registry import ReleaseReceipt, ReleaseRegistry, UndefinedReview


@pytest.mark.parametrize("case", ["rollback", "draft", "missing-validation"])
def test_unexpected_holdout_leaves_registry_unchanged(tmp_path: Path, case: str) -> None:
    """A malformed receipt must never tell the operator to restore a healthy workspace."""
    sample = json.loads((Path(__file__).parent / "fixtures/legacy-release.json").read_bytes())
    receipt = ReleaseReceipt.model_validate_json(json.dumps(sample["receipt"]))
    assert receipt.candidate and receipt.active
    candidate = receipt.candidate
    if case == "missing-validation":
        assert receipt.reference_evaluation
        model = candidate.model.model_copy(
            update={
                "lifecycle": "active",
                "baseline_artifact_ref": "sha256:" + receipt.reference_evaluation.artifact_sha256,
            }
        )
        candidate = candidate.model_copy(update={"model": model})
    invalid = ReleaseReceipt(
        operation_id="rejected",
        action="rollback" if case == "rollback" else "comparison",
        decision=receipt.decision if case == "draft" else None,
        candidate=None if case == "rollback" else candidate,
        reference_evaluation=None,
        active=receipt.active if case == "rollback" else None,
        activated=False,
        holdout=UndefinedReview(membership="a" * 64, panel_digest="b" * 64, rows=1),
    )
    registry = ReleaseRegistry(tmp_path / "control.sqlite")
    with registry.journal._connect() as db:
        before = list(db.iterdump())
    for _ in range(2):
        with pytest.raises(ValueError, match="^invalid reserved comparison$"):
            if case == "rollback":
                registry.apply(invalid, "c" * 64, None)
            else:
                registry._commit(invalid, "c" * 64, None, recomputed=True)
        with registry.journal._connect() as db:
            assert list(db.iterdump()) == before
