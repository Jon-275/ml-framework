"""Transactional active references, immutable release descriptions and retry receipts."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Annotated, Literal, Self

from ml_contracts import (
    Contract,
    EvaluationRecord,
    ForecastEvaluationRecord,
    ModelContract,
    PromotionDecision,
    PromotionPolicy,
    assess_candidate,
    canonical_digest,
)
from ml_contracts.base import Digest, Identifier
from ml_framework.algorithm_catalog import require_supported
from pydantic import Field, model_validator

from . import authority, forecast_support
from .artifacts import ArtifactStore
from .control import LeaseFence, RunJournal


class Release(Contract):
    """An immutable description of one evaluated, servable model release."""

    release_id: Digest
    model: ModelContract
    snapshot_id: Identifier
    artifact_sha256: Digest
    evaluation: EvaluationRecord | ForecastEvaluationRecord
    serving_mode: Literal["frozen-tabular", "frozen-origin-selector-v1"]

    @model_validator(mode="after")
    def coherent_release(self) -> Self:
        """The artifact, model and evaluation agree, and the serving mode fits the task."""
        if (
            self.artifact_sha256 != self.evaluation.artifact_sha256
            or self.model.model_id != self.evaluation.model_id
            or self.model.algorithm.task != self.evaluation.task
        ):
            raise ValueError("release model, artifact and evaluation disagree")
        if (self.model.algorithm.task == "forecasting") != (
            self.serving_mode == "frozen-origin-selector-v1"
        ):
            raise ValueError("serving mode does not match release task")
        return self


class ActiveModel(Contract):
    """A model's active reference: its generation, release and predecessor."""

    model_id: Identifier
    generation: Annotated[int, Field(ge=1)]
    release_id: Digest
    predecessor_id: Digest | None


class ReservedReview(Contract):
    """Scores and membership of the reserved partition used for one release decision."""

    candidate: EvaluationRecord
    reference: EvaluationRecord
    decision: PromotionDecision
    membership: Digest

    @property
    def rows(self) -> int:
        """Return the number of reserved observations."""
        return self.candidate.expected_rows

    @model_validator(mode="after")
    def consistent(self) -> Self:
        """Refuse evidence from a different pair or cohort."""
        if (
            self.decision.candidate_evaluation_digest != self.candidate.digest()
            or self.decision.reference_evaluation_digest != self.reference.digest()
            or self.candidate.panel_digest != self.reference.panel_digest
            or self.candidate.run_id != self.reference.run_id
            or self.candidate.policy_digest != self.decision.policy_digest
            or self.reference.policy_digest != self.decision.policy_digest
        ):
            raise ValueError("reserved evidence mismatch")
        return self


class UndefinedDecision(Contract):
    """Explicit refusal when there is no meaningful binary comparison."""

    status: Literal["blocked"] = "blocked"
    reason: Literal["only_one_class"] = "only_one_class"


class UndefinedReview(Contract):
    """Consume an unscorable partition without inventing metric values."""

    membership: Digest
    panel_digest: Digest
    rows: Annotated[int, Field(gt=0)]
    decision: UndefinedDecision = UndefinedDecision()


class ReleaseReceipt(Contract):
    """The idempotent record of one comparison or rollback operation."""

    operation_id: Identifier
    action: Literal["comparison", "rollback"]
    decision: PromotionDecision | None
    active: ActiveModel | None
    activated: bool
    candidate: Release | None
    reference_evaluation: EvaluationRecord | ForecastEvaluationRecord | None
    support: forecast_support.SupportEvidence | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    holdout: ReservedReview | UndefinedReview | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


def _claim_reserved(
    conn: sqlite3.Connection,
    receipt: ReleaseReceipt,
    claims: tuple[str, ...],
    policy: PromotionPolicy | None,
) -> None:
    """Commit a whole panel once, including an unsuccessful test, with its receipt."""
    release = receipt.candidate
    panel = receipt.holdout
    if (
        receipt.action != "comparison"
        or release is None
        or release.model.algorithm.task not in ("classification", "regression")
        or release.model.lifecycle != "active"
    ):
        if panel is not None:
            raise ValueError("invalid reserved comparison")
        return
    if not receipt.decision or receipt.decision.status != "eligible":
        if panel is not None:
            raise ValueError("invalid reserved comparison")
        if receipt.activated:
            raise ValueError("activation requires eligible validation")
        return
    if (
        panel is None
        or not policy
        or receipt.reference_evaluation is None
        or panel.rows != len(claims)
        or canonical_digest([*sorted(claims)]) != panel.membership
        or (
            isinstance(panel, ReservedReview)
            and (
                panel.candidate.run_id != release.evaluation.run_id
                or panel.candidate.artifact_sha256 != release.artifact_sha256
                or panel.reference.artifact_sha256 != receipt.reference_evaluation.artifact_sha256
                or panel.decision
                != assess_candidate(
                    policy,
                    panel.candidate,
                    panel.reference,
                    decided_at=panel.decision.decided_at,
                    gain=panel.decision.gain,
                )
            )
        )
        or receipt.activated != (panel.decision.status == "eligible")
    ):
        raise ValueError("invalid reserved comparison")
    conn.execute("""CREATE TABLE IF NOT EXISTS reserved_claims(
        member TEXT PRIMARY KEY, operation TEXT NOT NULL, evidence TEXT NOT NULL)""")
    digest = receipt.digest()
    try:
        conn.executemany(
            "INSERT INTO reserved_claims VALUES(?,?,?)",
            ((key, receipt.operation_id, digest) for key in claims),
        )
    except sqlite3.IntegrityError:
        raise ValueError("Reserved observations already consumed. Use a new cohort.") from None


def _guarded_models(conn: sqlite3.Connection) -> set[str]:
    """Reconcile the ledger in both directions before any new registry transition."""
    has_claims = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='reserved_claims'"
    ).fetchone()
    claimed = (
        {row[0] for row in conn.execute("SELECT DISTINCT operation FROM reserved_claims")}
        if has_claims
        else set()
    )
    models: set[str] = set()
    for operation, payload in conn.execute(
        "SELECT operation_id,payload FROM release_events "
        "WHERE json_extract(payload,'$.holdout') IS NOT NULL"
    ):
        receipt = ReleaseReceipt.model_validate_json(payload)
        if operation not in claimed or receipt.operation_id != operation or not receipt.candidate:
            raise ValueError("Incomplete reserved claim ledger. Restore the verified workspace.")
        _read_reserved(conn, receipt)
        models.add(receipt.candidate.model.model_id)
        claimed.remove(operation)
    if claimed:
        raise ValueError("Orphaned reserved claims. Restore the verified workspace.")
    return models


def _read_reserved(conn: sqlite3.Connection, receipt: ReleaseReceipt) -> ReleaseReceipt:
    """Require the original decision and every reserved key before replay or use."""
    panel = receipt.holdout
    release = receipt.candidate
    ledger = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='reserved_claims'"
    ).fetchone()
    if panel is None:
        if (
            ledger
            and conn.execute(
                "SELECT 1 FROM reserved_claims WHERE operation=? OR evidence=? LIMIT 1",
                (receipt.operation_id, receipt.digest()),
            ).fetchone()
        ):
            raise ValueError("Unexpected reserved evidence. Restore the verified workspace.")
        if (
            receipt.decision
            and receipt.decision.status == "eligible"
            and release
            and release.model.lifecycle == "active"
            and release.model.algorithm.task in ("classification", "regression")
        ):
            raise ValueError("Missing reserved evidence. Review prior releases offline.")
        return receipt
    if not ledger:
        raise ValueError("Missing reserved claim ledger. Restore the verified workspace.")
    evidence = receipt.digest()
    rows = conn.execute(
        "SELECT member,operation,evidence FROM reserved_claims "
        "WHERE operation=? OR evidence=? ORDER BY member",
        [receipt.operation_id, evidence],
    ).fetchall()
    members = [member for member, _, _ in rows]
    if (
        any(op != receipt.operation_id or pin != evidence for _, op, pin in rows)
        or len(members) != panel.rows
        or canonical_digest([*members]) != panel.membership
        or receipt.activated != (panel.decision.status == "eligible")
    ):
        raise ValueError("Incomplete reserved evidence. Restore the verified workspace.")
    return receipt


def _read_operation(conn: sqlite3.Connection, operation: str, payload: str) -> ReleaseReceipt:
    """Check the lookup key before returning any stored operation."""
    receipt = ReleaseReceipt.model_validate_json(payload)
    if receipt.operation_id != operation:
        raise ValueError("release operation identity mismatch")
    forecast_support.verify(conn, receipt)
    return _read_reserved(conn, receipt)


class ReleaseRegistry:
    """Releases, each model's active reference and idempotent operation receipts.

    :meth:`apply` is the one write that changes what is served (a promotion or
    a rollback of ``active_models``). When the caller holds a scheduler lease
    it passes the lease's :class:`~ml_adapters.control.LeaseFence`, and the
    write commits only while that lease generation is still current.
    """

    def __init__(self, database: Path) -> None:
        """Open (and migrate) the control database at ``database``."""
        self.journal = RunJournal(database)

    def check_fence(self, fence: LeaseFence) -> None:
        """Fail fast when ``fence`` is no longer current; :meth:`apply` checks it again.

        Raises:
            StaleLeaseError: the lease was taken over, swept or finished.
        """
        with self.journal._connect() as conn:
            conn.execute("BEGIN")  # a read: the authoritative check is in apply
            fence.check(conn)

    def active(
        self, model_id: str, *, connection: sqlite3.Connection | None = None
    ) -> ActiveModel | None:
        """The active reference of ``model_id``, or ``None`` before its first activation."""
        with self.journal._connect() if connection is None else nullcontext(connection) as conn:
            if connection is None:
                conn.execute("BEGIN")
            elif not conn.in_transaction:
                raise ValueError("Expected a registry transaction")
            row = conn.execute(
                "SELECT generation,release_id,predecessor_id FROM active_models WHERE model_id=?",
                [model_id],
            ).fetchone()
            if authority.enrolled(conn, model_id):
                authority.check_generation(conn, model_id, row)
            return (
                None
                if row is None
                else ActiveModel(
                    model_id=model_id,
                    generation=int(row[0]),
                    release_id=row[1],
                    predecessor_id=row[2],
                )
            )

    def release(self, release_id: str) -> Release:
        """The stored release ``release_id``.

        Raises:
            ValueError: no such release, or its row does not match its payload.
        """
        with self.journal._connect() as conn:
            row = conn.execute(
                "SELECT payload FROM releases WHERE release_id=?", [release_id]
            ).fetchone()
            if row is None:
                raise ValueError("unknown release")
            release = Release.model_validate_json(row[0])
            if release.release_id != release_id:
                raise ValueError("release row identity does not match payload")
            return release

    def authorized_release(
        self, model_id: str, release_id: str, *, conn: sqlite3.Connection | None = None
    ) -> Release:
        """Only use a release with its original activation evidence and verified bytes.

        Historical payloads stay readable through release() even when no longer safe to use.
        """
        if conn is None:
            with self.journal._connect() as reader:
                reader.execute("BEGIN")
                return self.authorized_release(model_id, release_id, conn=reader)
        row = conn.execute(
            """SELECT r.payload, e.payload, e.operation_id FROM releases r JOIN release_events e
               ON json_extract(e.payload,'$.candidate.release_id')=r.release_id
               WHERE r.release_id=? AND r.model_id=? AND json_extract(e.payload,'$.activated')=1
               AND json_extract(e.payload,'$.action')='comparison'""",
            [release_id, model_id],
        ).fetchone()
        if row is None:
            raise ValueError("Release lacks an activation record. Restore a verified version.")
        release = Release.model_validate_json(row[0])
        receipt = _read_operation(conn, row[2], row[1])
        if authority.enrolled(conn, model_id):
            pin = authority.spent(conn, model_id, receipt.operation_id)
            if (
                pin.action != "comparison"
                or pin.model != release.model.digest()
                or pin.artifact != release.artifact_sha256
                or pin.run_id != release.evaluation.run_id
                or pin.snapshot_id != release.snapshot_id
                or pin.policy != release.evaluation.policy_digest
            ):
                raise ValueError("Release does not match original approval")
        baseline = release.model.activation_baseline()
        root = conn.execute(
            """SELECT payload FROM release_events
               WHERE json_extract(payload,'$.active.model_id')=?
               AND json_extract(payload,'$.active.generation')=1
               AND json_extract(payload,'$.activated')=1""",
            [model_id],
        ).fetchone()
        original = ReleaseReceipt.model_validate_json(root[0]) if root else None
        if (
            original is None
            or original.reference_evaluation is None
            or original.reference_evaluation.artifact_sha256 != baseline
            or original.candidate is None
            or original.candidate.model.activation_baseline() != baseline
            or receipt.candidate != release
            or release.release_id != release_id
            or release.model.model_id != model_id
            or receipt.active is None
            or receipt.active.release_id != release_id
            or receipt.active.model_id != model_id
            or receipt.decision is None
            or receipt.decision.status != "eligible"
            or receipt.decision.schema_version != "0.2.0"
            or receipt.decision.candidate_evaluation_digest != release.evaluation.digest()
            or receipt.decision.policy_digest != release.evaluation.policy_digest
        ):
            raise ValueError(
                "Release does not match activation evidence. Restore a verified version."
            )
        artifacts = ArtifactStore(self.journal.database.parent / "artifacts")
        artifacts.verify(baseline)
        artifacts.verify(release.artifact_sha256)
        return release

    def _check_activation(
        self,
        conn: sqlite3.Connection,
        receipt: ReleaseReceipt,
        observed: ActiveModel | None,
        policy: PromotionPolicy | None,
    ) -> Release:
        """Validate the transition and return the release expected after the last write."""
        after = receipt.active
        if (
            after is None
            or after.generation != (observed.generation + 1 if observed else 1)
            or after.predecessor_id != (observed.release_id if observed else None)
        ):
            raise ValueError("activation requires the next generation and current predecessor")
        if receipt.action == "rollback":
            if (
                observed is None
                or observed.predecessor_id != after.release_id
                or receipt.candidate is not None
                or receipt.decision is not None
                or receipt.reference_evaluation is not None
            ):
                raise ValueError("rollback must restore the current predecessor")
            previous = self.authorized_release(after.model_id, after.release_id, conn=conn)
            require_supported(previous.model.algorithm.algorithm_id)
            return previous
        candidate = receipt.candidate
        decision = receipt.decision
        reference = receipt.reference_evaluation
        if candidate is None or decision is None or reference is None or policy is None:
            raise ValueError("activation requires a candidate, policy and comparison evidence")
        model = candidate.model
        require_supported(model.algorithm.algorithm_id)
        baseline = model.activation_baseline()
        if (
            after.release_id != candidate.release_id
            or after.model_id != model.model_id
            or policy.policy_id != model.promotion_policy_ref
            or decision.status != "eligible"
            or decision
            != assess_candidate(
                policy,
                candidate.evaluation,
                reference,
                decided_at=decision.decided_at,
                gain=decision.gain,
            )
        ):
            raise ValueError("activation does not match the eligible comparison")
        row = conn.execute(
            "SELECT result_json FROM runs WHERE run_id=? AND state='succeeded'",
            [candidate.evaluation.run_id],
        ).fetchone()
        if row is None:
            raise ValueError("activation requires a completed run")
        result = json.loads(row[0])
        if (
            result["model_contract_digest"] != model.digest()
            or result["snapshot"]["snapshot_id"] != candidate.snapshot_id
            or result["candidate"]["artifact_sha256"] != candidate.artifact_sha256
            or result["candidate"]["panel_digest"] != candidate.evaluation.panel_digest
            or result["candidate"]["policy_digest"] != policy.digest()
        ):
            raise ValueError("activation evidence does not match the completed run")
        recorded = result["decision"].get("gain")
        if (
            not recorded
            or not decision.gain
            or decision.gain.events != recorded["events"]
            or decision.gain.units != recorded["units"]
            or (not observed and result["decision"]["status"] != "eligible")
        ):
            raise ValueError("comparison evidence differs from the completed run")
        if observed:
            incumbent = self.authorized_release(after.model_id, observed.release_id, conn=conn)
            if (
                incumbent.artifact_sha256 != reference.artifact_sha256
                or incumbent.model.activation_baseline() != baseline
            ):
                raise ValueError("activation reference does not match the incumbent")
        elif (
            baseline != reference.artifact_sha256
            or result["baseline"]["artifact_sha256"] != baseline
        ):
            raise ValueError("activation reference does not match frozen baseline")
        artifacts = ArtifactStore(self.journal.database.parent / "artifacts")
        artifacts.verify(baseline)
        artifacts.verify(candidate.artifact_sha256)
        return candidate

    def promoted_run(self, model_id: str, run_id: str) -> bool:
        """Whether a committed comparison, activated or not, used run ``run_id`` of ``model_id``.

        Under any operation id: a comparison's receipt records the candidate
        release, whose evaluation names the run it came from. A rejection
        counts too: the decision was made on that run's result, so the run id
        must keep that result (a rebuild needs a new run id).
        """
        with self.journal._connect() as conn:
            rows = conn.execute("SELECT payload FROM release_events").fetchall()
        for (payload,) in rows:
            receipt = ReleaseReceipt.model_validate_json(payload)
            candidate = receipt.candidate
            if (
                receipt.action == "comparison"
                and candidate is not None
                and candidate.model.model_id == model_id
                and candidate.evaluation.run_id == run_id
            ):
                return True
        return False

    def receipt(self, operation_id: str, binding: str) -> ReleaseReceipt | None:
        """The stored receipt of ``operation_id``, or ``None`` if it never ran.

        Raises:
            ValueError: the operation id is bound to different inputs.
        """
        with self.journal._connect() as conn:
            row = conn.execute(
                "SELECT binding,payload FROM release_events WHERE operation_id=?", [operation_id]
            ).fetchone()
            if row is None:
                return None
            if row[0] != binding:
                raise ValueError("release operation ID already binds different inputs")
            return _read_operation(conn, operation_id, row[1])

    def apply(
        self,
        receipt: ReleaseReceipt,
        binding: str,
        expected: ActiveModel | None,
        *,
        fence: LeaseFence | None = None,
        policy: PromotionPolicy | None = None,
    ) -> ReleaseReceipt:
        """Replay an existing comparison or apply a verified rollback.

        Fresh comparisons require the service to reconstruct both sides from
        the artifacts. A caller-supplied statistic cannot authorize a write.
        """
        return self._commit(receipt, binding, expected, fence=fence, policy=policy)

    def _commit(
        self,
        receipt: ReleaseReceipt,
        binding: str,
        expected: ActiveModel | None,
        *,
        runtime: Callable[[], str] | None = None,
        change: authority.Change | None = None,
        reviewer: str | None = None,
        recomputed: bool = False,
        reviewed_support: str | None = None,
        claims: tuple[str, ...] = (),
        fence: LeaseFence | None = None,
        policy: PromotionPolicy | None = None,
    ) -> ReleaseReceipt:
        """Record ``receipt`` and, when it activates, move the active reference, atomically.

        One write transaction compares and sets the active reference against
        ``expected``, checks ``fence`` (when given) first, writes the release,
        the active reference and its readback, and stores the receipt under
        ``receipt.operation_id``. A repeated operation with the same binding
        returns the stored receipt and writes nothing.

        Args:
            receipt: The comparison or rollback outcome to record.
            binding: Digest of the inputs ``receipt.operation_id`` is bound to.
            expected: The active reference the decision was made against.
            policy: Evaluated policy for any new promotion.
            fence: The scheduler lease the caller writes under, or ``None``
                for a manual operation, which holds no lease.

        Raises:
            StaleLeaseError: ``fence`` is no longer current; nothing is written.
            ValueError: the operation id binds other inputs, the active
                generation changed, or the release or readback disagrees.
        """
        receipt = ReleaseReceipt.model_validate(receipt)
        with self.journal._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if fence is not None:
                # In the same transaction as the write: no takeover can commit
                # between this check and the active-reference change below.
                fence.check(conn)
            previous = conn.execute(
                "SELECT binding,payload FROM release_events WHERE operation_id=?",
                [receipt.operation_id],
            ).fetchone()
            if previous is not None:
                if previous[0] != binding:
                    raise ValueError("release operation ID already binds different inputs")
                return _read_operation(conn, receipt.operation_id, previous[1])
            model_id = (
                receipt.candidate.model.model_id
                if receipt.candidate
                else receipt.active.model_id
                if receipt.active
                else None
            )
            if model_id is None:
                raise ValueError("release receipt has no model identity")
            observed = self.active(model_id, connection=conn)
            if observed != expected:
                raise ValueError("active generation changed during comparison")
            if receipt.action != "rollback" and not recomputed:
                raise ValueError("New decisions must come from the comparison service")
            if authority.enrolled(conn, model_id):
                if change is None or runtime is None:
                    raise ValueError("This operation requires approval")
                target = receipt.candidate
                if receipt.action == "rollback" and receipt.active:
                    target = self.authorized_release(model_id, receipt.active.release_id, conn=conn)
                if target is None or target.model.model_id != model_id:
                    raise ValueError("Missing reviewed target")
                fresh = authority.proposal(
                    conn,
                    target.model,
                    receipt.operation_id,
                    runtime(),
                    target.evaluation.run_id if receipt.action == "comparison" else None,
                )
                if (
                    fresh != change
                    or target.artifact_sha256 != fresh.artifact
                    or target.evaluation.policy_digest != fresh.policy
                ):
                    raise ValueError("The reviewed release changed")
                authority.verify_history(conn, self.journal.database.parent, fresh)
                authority.check(conn, fresh, reviewer, spend=True)
            elif change is not None:
                raise ValueError("Missing enrollment")
            incumbent = (
                self.authorized_release(model_id, observed.release_id, conn=conn)
                if receipt.support and observed
                else None
            )
            forecast_support.record(
                conn, model_id, receipt, reviewed_support, self.journal.database.parent, incumbent
            )
            guarded = _guarded_models(conn)
            if receipt.activated and model_id in guarded:
                target = receipt.candidate
                if receipt.action == "rollback" and receipt.active:
                    target = self.authorized_release(model_id, receipt.active.release_id, conn=conn)
                if target is None or target.model.lifecycle != "active":
                    raise ValueError(
                        "This model requires an active contract with reserved evidence"
                    )
            _claim_reserved(conn, receipt, claims, policy)
            expected_release = receipt.candidate
            if receipt.activated:
                expected_release = self._check_activation(conn, receipt, observed, policy)
            if receipt.candidate is not None:
                candidate = receipt.candidate
                existing = conn.execute(
                    "SELECT payload FROM releases WHERE release_id=?", [candidate.release_id]
                ).fetchone()
                if existing is not None and existing[0] != candidate.model_dump_json():
                    raise ValueError("release identity conflict")
                conn.execute(
                    "INSERT OR IGNORE INTO releases VALUES (?,?,?,?)",
                    [
                        candidate.release_id,
                        model_id,
                        candidate.artifact_sha256,
                        candidate.model_dump_json(),
                    ],
                )
            if receipt.activated:
                if receipt.active is None:
                    raise ValueError("activation requires an active reference")
                active = receipt.active
                conn.execute(
                    (
                        "INSERT INTO active_models VALUES (?,?,?,?) ON "
                        "CONFLICT(model_id) DO UPDATE SET "
                        "generation=excluded.generation,release_id=excluded.release_id,pr"
                        "edecessor_id=excluded.predecessor_id"
                    ),
                    [active.model_id, active.generation, active.release_id, active.predecessor_id],
                )
            payload = receipt.model_dump_json()
            conn.execute(
                "INSERT INTO release_events VALUES (?,?,?)",
                [receipt.operation_id, binding, payload],
            )
            event = conn.execute(
                "SELECT binding,payload FROM release_events WHERE operation_id=?",
                (receipt.operation_id,),
            ).fetchone()
            if event != (binding, payload):
                raise ValueError("release operation readback failed")
            forecast_support.verify(conn, receipt)
            _read_reserved(conn, receipt)
            if authority.enrolled(conn, model_id) != (change is not None):
                raise ValueError("enrollment readback failed")
            if change and authority.spent(conn, model_id, receipt.operation_id) != change:
                raise ValueError("approval readback failed")
            if self.active(model_id, connection=conn) != (
                receipt.active if receipt.activated else observed
            ):
                raise ValueError("activation readback failed")
            if expected_release is not None:
                row = conn.execute(
                    "SELECT model_id,artifact,payload FROM releases WHERE release_id=?",
                    (expected_release.release_id,),
                ).fetchone()
                if (
                    row is None
                    or row[:2] != (model_id, expected_release.artifact_sha256)
                    or (
                        receipt.candidate is not None
                        and row[2] != expected_release.model_dump_json()
                    )
                    or Release.model_validate_json(row[2]) != expected_release
                ):
                    raise ValueError("release readback failed")
        return receipt
