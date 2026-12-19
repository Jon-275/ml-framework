"""Verify one completed binary experiment on a stopped workspace copy."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ml_adapters.artifacts import ArtifactStore
from ml_adapters.control import saved_inventory, saved_run
from ml_adapters.run_inventory import AttemptInventory, RuntimeInventory, capture_inventory
from ml_contracts import canonical_digest

from .runner import RunResult, runtime_digest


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


@dataclass(frozen=True)
class InventoryReview:
    """Differences from training to the reviewing process. Changed versions are old, new."""

    status: Literal["unknown", "different", "unqualified", "qualified"]
    added: tuple[tuple[str, str], ...] = ()
    removed: tuple[tuple[str, str], ...] = ()
    changed: tuple[tuple[str, str, str], ...] = ()
    environment: tuple[str, ...] = ()


def compare_inventory(
    saved: AttemptInventory | None,
    current: RuntimeInventory,
    *,
    runtime_matches: bool,
    attempt_inventory_digest: str | None,
    qualified_inventory_digest: str | None,
) -> InventoryReview:
    """Compare with independent attempt and approved environment digests.

    Qualification only clears the environment check. This does not establish
    prediction parity, verify an installation's origin or authorize any action.
    """
    if attempt_inventory_digest is not None and (
        saved is None or saved.digest() != attempt_inventory_digest
    ):
        raise ValueError("missing or inconsistent pinned inventory")
    if saved is None:
        return InventoryReview("unknown")
    original = saved.inventory
    before = dict(original.distributions)
    after = dict(current.distributions)
    fields = ("implementation", "python", "platform", "machine", "lock_sha256")
    environment = tuple(k for k in fields if getattr(original, k) != getattr(current, k))
    if not runtime_matches:
        environment += ("runtime",)
    if original == current and not environment:
        if (
            original.lock_sha256 is not None
            and attempt_inventory_digest is not None
            and original.digest() == qualified_inventory_digest
        ):
            return InventoryReview("qualified")
        return InventoryReview("unqualified")
    return InventoryReview(
        "different",
        added=tuple((k, after[k]) for k in sorted(after.keys() - before.keys())),
        removed=tuple((k, before[k]) for k in sorted(before.keys() - after.keys())),
        changed=tuple(
            (k, before[k], after[k])
            for k in sorted(before.keys() & after.keys())
            if before[k] != after[k]
        ),
        environment=environment,
    )


def inspect_inventory(
    root: Path,
    pin: Receipt,
    *,
    attempt_inventory_digest: str | None,
    qualified_inventory_digest: str | None,
) -> InventoryReview:
    """Review one binary run on a trusted stopped copy against the local installation."""
    result = inspect_run(root, pin)
    try:
        saved = saved_inventory(root / "control.sqlite", pin.run_id, pin.attempt)
        if saved is not None and (
            saved.binding != pin.binding or saved.result_digest != pin.digest
        ):
            raise ValueError
        if saved is None and attempt_inventory_digest is None:
            return InventoryReview("unknown")
        return compare_inventory(
            saved,
            capture_inventory(),
            runtime_matches=runtime_digest() == result.runtime_digest,
            attempt_inventory_digest=attempt_inventory_digest,
            qualified_inventory_digest=qualified_inventory_digest,
        )
    except (sqlite3.Error, OSError, ValueError, TypeError, RuntimeError, ImportError):
        raise ValueError("Inventory withheld. Check the saved attempt and installation.") from None
