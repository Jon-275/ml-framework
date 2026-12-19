"""Single-use review of an exact local registry change on a trusted host."""

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from ml_contracts import Contract, ModelContract, canonical_digest
from ml_contracts.base import Digest, Identifier

from .control import SAVED_RUN, RunJournal
from .snapshots import SnapshotStore


class Change(Contract):
    """The immutable facts to review before one decision."""

    operation: Identifier
    model_id: Identifier
    action: Literal["comparison", "rollback"]
    current: tuple[int, Digest, Digest | None] | None
    run_id: Identifier
    attempt: int
    binding: Digest
    result: Digest
    model: Digest
    policy: Digest
    snapshot_id: Identifier
    snapshot: Digest
    artifact: Digest
    runtime: Digest


class Approval(Contract):
    """One named reviewer and UTC interval on the reviewed change."""

    change: Change
    reviewer: Identifier
    issued: datetime
    expires: datetime


def _now() -> datetime:
    """Use the local operator's trusted clock."""
    return datetime.now(UTC)


def enrolled(db: sqlite3.Connection, model_id: str) -> bool:
    """Keep historical workspaces unchanged and reject partial installations."""
    names = {
        row[0]
        for row in db.execute("""SELECT name FROM sqlite_master
        WHERE name IN ('release_enrollment','release_approvals','require_approval')""")
    }
    if not names:
        return False
    if len(names) != 3:
        raise ValueError("Incomplete release controls. Restore a verified workspace.")
    present = (
        db.execute("SELECT 1 FROM release_enrollment WHERE model_id=?", (model_id,)).fetchone()
        is not None
    )

    if (
        not present
        and db.execute("SELECT 1 FROM release_approvals WHERE model_id=?", (model_id,)).fetchone()
    ):
        raise ValueError("Incomplete release enrollment. Restore a verified workspace.")
    return present


def enroll(root: Path, model_id: str) -> None:
    """Require review from the first comparison. Upgrade all writers before enrollment."""
    with RunJournal(root / "control.sqlite")._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        if enrolled(db, model_id):
            return
        if db.execute(
            "SELECT 1 FROM releases WHERE model_id=? UNION "
            "SELECT 1 FROM active_models WHERE model_id=?",
            (model_id, model_id),
        ).fetchone():
            raise ValueError("Use a new model identity before its first comparison")
        db.execute("CREATE TABLE IF NOT EXISTS release_enrollment(model_id TEXT PRIMARY KEY)")
        db.execute("""CREATE TABLE IF NOT EXISTS release_approvals(
            operation TEXT PRIMARY KEY,model_id TEXT NOT NULL,payload TEXT NOT NULL,
            digest TEXT NOT NULL,state TEXT NOT NULL
            CHECK(state IN ('approved','revoked','spent')))""")
        db.execute("""CREATE TRIGGER IF NOT EXISTS require_approval BEFORE INSERT ON release_events
            WHEN EXISTS(SELECT 1 FROM release_enrollment WHERE model_id=coalesce(
                json_extract(NEW.payload,'$.candidate.model.model_id'),
                json_extract(NEW.payload,'$.active.model_id')))
            AND NOT EXISTS(SELECT 1 FROM release_approvals WHERE operation=NEW.operation_id
                AND state='spent')
            BEGIN SELECT RAISE(ABORT,'Release requires approval'); END""")
        db.execute("INSERT INTO release_enrollment VALUES(?)", (model_id,))


def proposal(
    db: sqlite3.Connection, model: ModelContract, operation: str, runtime: str, run_id: str | None
) -> Change:
    """Rebuild pins from the authoritative generation and successful attempt."""
    key = model.model_id
    if (
        not enrolled(db, key)
        or model.lifecycle != "active"
        or model.algorithm.task not in ("classification", "regression")
    ):
        raise ValueError("Review requires an enrolled active tabular model")
    model.activation_baseline()
    current = db.execute(
        "SELECT generation,release_id,predecessor_id FROM active_models WHERE model_id=?", (key,)
    ).fetchone()
    action: Literal["comparison", "rollback"] = "comparison"
    if run_id is None:
        action = "rollback"
        prior = db.execute(
            """SELECT json_extract(payload,'$.evaluation.run_id') FROM releases
                WHERE model_id=? AND release_id=?""",
            (key, current[2] if current else None),
        ).fetchone()
        if not prior:
            raise ValueError("No predecessor to restore")
        run_id = prior[0]
    row = db.execute(SAVED_RUN, (run_id,)).fetchone()
    if not row:
        raise ValueError("Review requires a completed run")
    result = json.loads(row[3])
    if (
        result["model_contract_digest"] != model.digest()
        or result["runtime_digest"] != runtime
        or result["run_id"] != run_id
        or result["model_id"] != key
        or result.get("not_reusable")
    ):
        raise ValueError("Review requires the original model, run and runtime")
    return Change(
        operation=operation,
        model_id=key,
        action=action,
        current=current,
        run_id=row[0],
        attempt=row[2],
        binding=row[1],
        result=canonical_digest(row[3]),
        model=model.digest(),
        policy=result["candidate"]["policy_digest"],
        snapshot_id=result["snapshot"]["snapshot_id"],
        snapshot=result["snapshot_manifest_digest"],
        artifact=result["artifact_sha256"],
        runtime=runtime,
    )


def approve(root: Path, change: Change, reviewer: str, expires: datetime) -> None:
    """Record the independently reviewed proposal. Execution rechecks every pin."""
    with RunJournal(root / "control.sqlite")._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        decision = Approval(change=change, reviewer=reviewer, issued=_now(), expires=expires)
        if (
            not enrolled(db, change.model_id)
            or expires.tzinfo != UTC
            or expires <= decision.issued
            or db.execute(
                "SELECT 1 FROM release_events WHERE operation_id=?", (change.operation,)
            ).fetchone()
        ):
            raise ValueError("Use a fresh operation and future UTC expiry")
        db.execute(
            "INSERT INTO release_approvals VALUES(?,?,?,?,'approved')",
            (change.operation, change.model_id, decision.model_dump_json(), decision.digest()),
        )


def revoke(root: Path, operation: str) -> None:
    """Withdraw an unspent operation even when artifacts are unavailable."""
    with RunJournal(root / "control.sqlite")._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        if (
            db.execute(
                "UPDATE release_approvals SET state='revoked' "
                "WHERE operation=? AND state='approved'",
                (operation,),
            ).rowcount
            != 1
        ):
            raise ValueError("Approval missing, revoked or already spent")


def check(
    db: sqlite3.Connection, change: Change, reviewer: str | None, *, spend: bool = False
) -> None:
    """Check before scoring and again under the registry write lock."""
    row = db.execute(
        """SELECT payload,digest FROM release_approvals
        WHERE operation=? AND model_id=? AND state='approved'""",
        (change.operation, change.model_id),
    ).fetchone()
    decision = Approval.model_validate_json(row[0]) if row else None
    if (
        decision is None
        or decision.digest() != row[1]
        or decision.change != change
        or decision.reviewer != reviewer
        or not decision.issued <= _now() < decision.expires
    ):
        raise ValueError("Release withheld. Review this operation and the current generation.")
    if spend:
        if (
            db.execute(
                "UPDATE release_approvals SET state='spent' WHERE operation=? AND state='approved'",
                (change.operation,),
            ).rowcount
            != 1
        ):
            raise ValueError("Approval unavailable")


def spent(db: sqlite3.Connection, key: str, operation: str) -> Change:
    """Require the retained decision behind a committed operation."""
    row = db.execute(
        """SELECT payload,digest FROM release_approvals
        WHERE operation=? AND model_id=? AND state='spent'""",
        (operation, key),
    ).fetchone()
    if row is None:
        raise ValueError("Missing original approval")
    original = Approval.model_validate_json(row[0])
    pin = original.change
    if original.digest() != row[1] or pin.operation != operation or pin.model_id != key:
        raise ValueError("Inconsistent original approval")
    return pin


def check_generation(
    db: sqlite3.Connection, key: str, current: tuple[int, str, str | None] | None
) -> None:
    """Reconcile the complete approved activation sequence, including earlier restores."""
    expected: tuple[int, str, str | None] | None = None
    events = db.execute(
        """SELECT operation_id,json_extract(payload,'$.action'),
        json_extract(payload,'$.active.generation'),json_extract(payload,'$.active.release_id'),
        json_extract(payload,'$.active.predecessor_id') FROM release_events
        WHERE json_extract(payload,'$.activated')=1 AND json_extract(payload,'$.active.model_id')=?
        ORDER BY 3""",
        (key,),
    )
    for index, (op, action, generation, release, previous) in enumerate(events, 1):
        pin = spent(db, key, op)
        if (
            generation != index
            or pin.current != expected
            or pin.action != action
            or previous != (expected[1] if expected else None)
            or (action == "rollback" and (not expected or release != expected[2]))
        ):
            raise ValueError("Inconsistent generation history")
        expected = (generation, release, previous)
    if (
        expected != current
        or db.execute(
            """SELECT 1 FROM release_approvals a
        LEFT JOIN release_events e ON a.operation=e.operation_id
        WHERE a.model_id=? AND a.state='spent' AND e.operation_id IS NULL""",
            (key,),
        ).fetchone()
    ):
        raise ValueError("Restore the complete generation history")


def verify_history(db: sqlite3.Connection, root: Path, change: Change) -> None:
    """Match every referenced snapshot to the approved run that produced it."""
    check_generation(db, change.model_id, change.current)
    pins = [change]
    if change.current:
        targets = change.current[1:] if change.action == "rollback" else (change.current[1],)
        for target in targets:
            row = db.execute(
                """SELECT operation_id FROM release_events
                WHERE json_extract(payload,'$.activated')=1
                AND json_extract(payload,'$.candidate.release_id')=?""",
                (target,),
            ).fetchone()
            if row is None:
                raise ValueError("Missing original comparison")
            pin = spent(db, change.model_id, row[0])
            if pin.action != "comparison":
                raise ValueError("Invalid approval")
            pins.append(pin)
    for pin in pins:
        saved = db.execute(SAVED_RUN, (pin.run_id,)).fetchone()
        if (
            not saved
            or saved[1] != pin.binding
            or saved[2] != pin.attempt
            or canonical_digest(saved[3]) != pin.result
        ):
            raise ValueError("Original run changed")
        manifest, _ = SnapshotStore(root / "snapshots").load(pin.snapshot_id)
        if manifest.digest() != pin.snapshot:
            raise ValueError("Original snapshot changed")
