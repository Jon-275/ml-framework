"""Local delivery rehearsal. No service credentials, deployment APIs or real approvals."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from sqlite3 import Connection
from uuid import uuid4

from ml_adapters.staging import Destination, SQLiteStage, transaction
from ml_contracts.base import Contract, Identifier
from ml_contracts.staging import (
    Approval,
    Candidate,
    Deployment,
    Evidence,
    Receipt,
    Revocation,
    Score,
    batch_digest,
)


class _Scope(Contract):
    tenant: Identifier
    target: Identifier
    reviewer: Identifier
    operator: Identifier


def _now() -> datetime:
    return datetime.now(UTC)


class Rehearsal:
    """Control a simulated destination, isolated from production registries.

    resolve must rebuild the evidence independently from the evaluated run, model
    bytes and governed lineage. It must be read-only and may be called under lock.
    Roles are labels for exercises only. Local evidence is not authenticated.
    """

    def __init__(
        self,
        workspace: Path,
        *,
        tenant: str,
        target: str,
        reviewer: str,
        operator: str,
        resolve: Callable[[str], Evidence],
    ) -> None:
        if reviewer == operator:
            raise ValueError("Separate reviewer and operator required")
        self.scope = _Scope(tenant=tenant, target=target, reviewer=reviewer, operator=operator)
        self.resolve = resolve
        workspace.mkdir(parents=True, exist_ok=True)
        self.path = workspace / "rehearsal.sqlite"
        stage = workspace / "stage.sqlite"
        with transaction(self.path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS scope(config TEXT PRIMARY KEY)")
            db.execute("""CREATE TABLE IF NOT EXISTS stage_setup(
                        token TEXT PRIMARY KEY NOT NULL, ready INTEGER NOT NULL)""")
            prior = db.execute("SELECT config FROM scope").fetchone()
            if prior and prior[0] != self.scope.digest():
                raise ValueError("Wrong tenant, target or roles")
            if prior is None:
                if stage.exists() or stage.is_symlink():
                    raise ValueError("Unclaimed stage. Reconcile before continuing.")
                db.execute("INSERT INTO scope VALUES(?)", (self.scope.digest(),))
                db.execute("INSERT INTO stage_setup VALUES(?,0)", (uuid4().hex,))
                db.execute("""CREATE TABLE attempts(run TEXT, attempt TEXT, evidence TEXT,
                             receipt TEXT, PRIMARY KEY(run,attempt))""")
                db.execute("""CREATE TABLE approvals(id TEXT PRIMARY KEY, payload TEXT NOT NULL,
                             revocation TEXT)""")
                db.execute("""CREATE TABLE history(generation INTEGER PRIMARY KEY,
                             payload TEXT NOT NULL)""")

        # Reserve the scope before publishing any stage file. A concurrent opener
        # may have finished setup by the time we acquire the control lock again.
        with transaction(self.path) as db:
            if db.execute("SELECT config FROM scope").fetchall() != [(self.scope.digest(),)]:
                raise ValueError("Wrong tenant, target or roles")
            setup = db.execute("SELECT token,ready FROM stage_setup").fetchall()
            self._token: str | None = None
            if not setup:  # Existing scoped workspaces predate setup tokens.
                legacy = SQLiteStage(stage, initialize=False, history_only=True)
                legacy.verify_legacy()
                self.destination: Destination = legacy
                return
            if len(setup) != 1 or setup[0][1] not in (0, 1):
                raise ValueError("Ambiguous staging setup")
            token, ready = setup[0]
            self._token = token
            if not ready and any(
                db.execute(query).fetchone()
                for query in (
                    "SELECT 1 FROM attempts",
                    "SELECT 1 FROM approvals",
                    "SELECT 1 FROM history",
                )
            ):
                raise ValueError("Pending stage has prior activity")
            self.destination = SQLiteStage(stage, initialize=not ready, token=token)
            if not ready:
                db.execute("UPDATE stage_setup SET ready=1 WHERE token=?", (token,))

    @contextmanager
    def _control(self, *, inspect_history: bool = False) -> Iterator[Connection]:
        """Bind every decision to the scoped controller inside its write lock."""
        if self._token is None and not inspect_history:
            raise ValueError("Legacy staging history only. Start a fresh workspace.")
        with transaction(self.path, existing=True) as db:
            expected = [(self._token, 1)] if self._token is not None else []
            if (
                db.execute("SELECT config FROM scope").fetchall() != [(self.scope.digest(),)]
                or db.execute("SELECT token,ready FROM stage_setup").fetchall() != expected
            ):
                raise ValueError("Staging controller changed. Reconcile before continuing.")
            yield db

    def _verify(self, evidence: Evidence) -> None:
        if (
            (evidence.tenant, evidence.target) != (self.scope.tenant, self.scope.target)
            or evidence.owner in (self.scope.reviewer, self.scope.operator)
            or not evidence.eligible
            or self.resolve(evidence.run_id).digest() != evidence.digest()
            or evidence.valid_until <= _now()
        ):
            raise ValueError("Stale, ineligible or mismatched evidence")

    def stage(self, evidence: Evidence, rows: tuple[Score, ...], attempt_id: str) -> Receipt:
        """Commit the intent first. Replay the same attempt to settle uncertainty."""
        if evidence.rows_digest != batch_digest(rows):
            raise ValueError("Scored values differ from the evaluated batch")
        expected = Receipt(
            evidence_digest=evidence.digest(),
            attempt_id=attempt_id,
            rows_digest=evidence.rows_digest,
            count=len(rows),
            distinct_keys=len(rows),
        )
        key = (evidence.run_id, attempt_id)
        with self._control() as db:
            self._verify(evidence)
            for attempt, binding, receipt in db.execute(
                "SELECT attempt,evidence,receipt FROM attempts WHERE run=?", (evidence.run_id,)
            ):
                if binding != expected.evidence_digest:
                    raise ValueError("Run ID already bound to different evidence")
                if attempt != attempt_id and receipt is None:
                    raise ValueError("First reconcile the outstanding attempt with its original ID")
            db.execute(
                "INSERT OR IGNORE INTO attempts VALUES(?,?,?,NULL)",
                (*key, expected.evidence_digest),
            )
        with self._control() as db:
            self._verify(evidence)
            saved = db.execute(
                "SELECT receipt FROM attempts WHERE run=? AND attempt=?", key
            ).fetchone()
            if saved is None:
                raise ValueError("Delivery intent missing")
            actual = self.destination.read(evidence, attempt_id)
            if saved[0] is not None:
                if actual != expected or Receipt.model_validate_json(saved[0]) != expected:
                    raise ValueError("Previously verified receipt no longer matches")
                return expected
            if actual is None:
                self.destination.write(evidence, rows, attempt_id)
                actual = self.destination.read(evidence, attempt_id)
            if actual != expected:
                raise ValueError("Cannot confirm readback. Reconcile before continuing.")
            db.execute(
                "UPDATE attempts SET receipt=? WHERE run=? AND attempt=?",
                (actual.model_dump_json(), *key),
            )
            return actual

    def _candidate(self, db: Connection, run_id: str) -> Candidate:
        current = self.resolve(run_id)
        if current.run_id != run_id:
            raise ValueError("Mixed run identities")
        self._verify(current)
        receipts = []
        for attempt, payload in db.execute(
            "SELECT attempt,receipt FROM attempts WHERE run=? ORDER BY rowid", (run_id,)
        ):
            if payload is None:
                raise ValueError("Unsettled attempt. Reconcile first.")
            receipt = Receipt.model_validate_json(payload)
            if receipt.evidence_digest != current.digest():
                raise ValueError("Stale or mismatched evidence")
            if self.destination.read(current, attempt) != receipt:
                raise ValueError("Stale destination receipt")
            receipts.append(receipt)
        if len(receipts) < 2:
            raise ValueError("Require two distinct verified writes")
        return Candidate(evidence=current, receipts=(receipts[0], receipts[1]))

    def candidate(self, run_id: str) -> Candidate:
        """Rebuild from current source and verified destination records."""
        with self._control(inspect_history=True) as db:
            return self._candidate(db, run_id)

    def approve(self, candidate: Candidate, reviewer: str, expires: datetime) -> Approval:
        """Record independent review for one candidate and expiry window."""
        with self._control() as db:
            if (
                reviewer != self.scope.reviewer
                or self._candidate(db, candidate.evidence.run_id) != candidate
            ):
                raise ValueError("Invalid reviewer or candidate")
            approval = Approval(
                candidate=candidate, reviewer=reviewer, issued=_now(), expires=expires
            )
            db.execute(
                "INSERT INTO approvals VALUES(?,?,NULL)",
                (approval.digest(), approval.model_dump_json()),
            )
            return approval

    def revoke(self, approval: Approval, reviewer: str) -> Revocation:
        """Withdraw an approval even when its supporting data is unavailable."""
        if reviewer != self.scope.reviewer:
            raise ValueError("Only the assigned reviewer can revoke")
        record = Revocation(approval_digest=approval.digest(), reviewer=reviewer, revoked_at=_now())
        with self._control() as db:
            if not db.execute(
                """UPDATE approvals SET revocation=?
                              WHERE id=? AND revocation IS NULL""",
                (record.model_dump_json(), record.approval_digest),
            ).rowcount:
                raise ValueError("Approval missing or already revoked")
        return record

    def _authorized(self, db: Connection, approval: Approval) -> None:
        proof = db.execute(
            "SELECT payload,revocation FROM approvals WHERE id=?", (approval.digest(),)
        ).fetchone()
        if not proof or proof[1] or Approval.model_validate_json(proof[0]) != approval:
            raise ValueError("Approval missing, changed or revoked")
        if (
            approval.reviewer != self.scope.reviewer
            or self._candidate(db, approval.candidate.evidence.run_id) != approval.candidate
            or not approval.issued <= _now() < approval.expires
        ):
            raise ValueError("Stale or mismatched approval")

    def _append(self, db: Connection, record: Deployment) -> Deployment:
        db.execute("INSERT INTO history VALUES(?,?)", (record.generation, record.model_dump_json()))
        if self._current(db) != record:
            raise ValueError("Simulated deployment readback failed")
        return record

    @staticmethod
    def _current(db: Connection) -> Deployment | None:
        row = db.execute(
            "SELECT generation,payload FROM history ORDER BY generation DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        record = Deployment.model_validate_json(row[1])
        if row[0] != record.generation:
            raise ValueError("Invalid generation")
        return record

    def _fence(self, db: Connection, operator: str, expected: int) -> Deployment | None:
        current = self._current(db)
        if operator != self.scope.operator or (current.generation if current else 0) != expected:
            raise ValueError("Wrong operator or stale active generation")
        return current

    def active(self) -> Deployment | None:
        """Refuse a stale pointer even if it was valid at deployment."""
        with self._control() as db:
            current = self._current(db)
            if current is None or current.state == "manual":
                return None
            if current.approval is None:
                raise ValueError("Missing active approval")
            self._authorized(db, current.approval)
            return current

    def deploy(self, approval: Approval, operator: str, expected_generation: int) -> Deployment:
        """Atomically check authority and advance the simulated generation."""
        with self._control() as db:
            current = self._fence(db, operator, expected_generation)
            self._authorized(db, approval)
            if (
                current
                and current.approval
                and current.approval.candidate.evidence.run_id == approval.candidate.evidence.run_id
            ):
                raise ValueError("Run already active. Keep its predecessor for recovery.")

            return self._append(
                db,
                Deployment(
                    generation=expected_generation + 1,
                    operator=operator,
                    recorded=_now(),
                    state="deployed",
                    approval=approval,
                ),
            )

    def _verify_fallback(self, db: Connection, approval: Approval) -> None:
        """Treat any failure in external readback or evidence resolution as a failed check."""
        try:
            self._authorized(db, approval)
        except Exception as error:
            raise ValueError("Cannot verify fallback") from error

    def rollback(self, operator: str, expected_generation: int) -> Deployment:
        """Restore an authorized predecessor or persist a manual stop."""
        with self._control() as db:
            current = self._fence(db, operator, expected_generation)
            previous = db.execute(
                "SELECT payload FROM history WHERE generation=?", (expected_generation - 1,)
            ).fetchone()
            approval = None
            if previous and current and current.state == "deployed" and current.approval:
                try:
                    prior = Deployment.model_validate_json(previous[0])
                    if (
                        prior.approval
                        and prior.state != "manual"
                        and prior.generation == expected_generation - 1
                        and prior.approval.candidate.evidence.run_id
                        != current.approval.candidate.evidence.run_id
                    ):
                        self._verify_fallback(db, prior.approval)
                        approval = prior.approval
                except ValueError:
                    # An unavailable fallback must never keep a known bad version serving.
                    approval = None
            return self._append(
                db,
                Deployment(
                    generation=expected_generation + 1,
                    operator=operator,
                    recorded=_now(),
                    state="manual" if approval is None else "restored",
                    approval=approval,
                ),
            )
