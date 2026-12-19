"""Verify one completed binary experiment on a stopped workspace copy."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from ml_adapters.artifacts import ArtifactStore
from ml_adapters.control import saved_run
from ml_contracts import canonical_digest

from .runner import RunResult


@dataclass(frozen=True)
class Receipt:
    """Independent identifiers retained before copying a trusted workspace."""

    run_id: str
    attempt: int
    binding: str
    digest: str


def _check_links(result: RunResult, pin: Receipt) -> None:
    """Bind both evaluations to the original runtime, validation panel and decision."""
    decision = result.decision
    binding = canonical_digest(
        dict(
            model=result.model_contract_digest,
            policy=decision.policy_digest,
            snapshot=result.snapshot_manifest_digest,
            runtime=result.runtime_digest,
        )
    )
    if (
        result.run_id != pin.run_id
        or result.digest() != pin.digest
        or binding != pin.binding
        or decision.model_id != result.model_id
        or result.prediction_rows != result.snapshot.row_count
        or min(result.training_rows, result.validation_rows, result.audit_rows_reserved) < 0
        or result.training_rows + result.validation_rows + result.audit_rows_reserved
        > result.prediction_rows
    ):
        raise ValueError
    candidate = result.candidate
    for record, artifact, reference, evaluation in (
        (
            candidate,
            result.artifact_sha256,
            decision.candidate_sha256,
            decision.candidate_evaluation_digest,
        ),
        (
            result.baseline,
            result.baseline_sha256,
            decision.reference_sha256,
            decision.reference_evaluation_digest,
        ),
    ):
        if (
            record.run_id != pin.run_id
            or record.model_id != result.model_id
            or record.task != "classification"
            or record.policy_digest != decision.policy_digest
            or record.metric != candidate.metric
            or record.panel_digest != candidate.panel_digest
            or record.evaluation_start != candidate.evaluation_start
            or record.evaluation_end != candidate.evaluation_end
            or record.trained_through != candidate.trained_through
            or record.expected_rows != result.validation_rows
            or record.predicted_rows != result.validation_rows
            or artifact != reference
            or record.artifact_sha256 != artifact
            or record.digest() != evaluation
        ):
            raise ValueError


def inspect_run(root: Path, pin: Receipt) -> RunResult:
    """Verify the journal and both artifact files without loading saved models.

    Only use a closed, checkpointed, private copy with known provenance.
    A match does not check predictions or approve reuse. On any failure
    preserve this copy and restore an intact generation before retrying.
    """
    problem = "journal"
    try:
        if root.is_symlink() or type(pin.attempt) is not int:
            raise ValueError
        saved = saved_run(root / "control.sqlite", pin.run_id)
        if saved.binding != pin.binding or saved.attempt != pin.attempt:
            raise ValueError
        problem = "receipt"
        result = RunResult.model_validate_json(saved.result_json)
        _check_links(result, pin)
        problem = "artifacts"
        directory = root / "artifacts"
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError
        store = ArtifactStore(directory)
        for digest in (result.artifact_sha256, result.baseline_sha256):
            path = directory / f"{digest}.joblib"
            if path.is_symlink() or not path.is_file():
                raise ValueError
            store.verify(digest)
        return result
    except (sqlite3.Error, OSError, ValueError, TypeError, ArithmeticError, RuntimeError):
        raise ValueError(
            f"Run evidence withheld. Check the saved {problem} on an isolated copy."
        ) from None
