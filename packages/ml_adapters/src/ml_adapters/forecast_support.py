"""An immutable forecast rule per model and transactional pins for its release evidence."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal

from ml_contracts import Contract, ForecastEvaluationRecord, PromotionDecision, canonical_digest
from ml_contracts.base import Digest
from ml_contracts.promotion import ForecastSupportRule
from ml_framework.forecasting import BacktestPlan
from ml_framework.promotion_evidence import ForecastSupportPlan, review_forecast
from pydantic import AwareDatetime

from .control import SAVED_RUN
from .run_inventory import AttemptInventory

if TYPE_CHECKING:
    from .registry import ReleaseReceipt


class Declaration(Contract):
    """Keep the original rule and effective time together through retries."""

    rule: ForecastSupportRule
    declared_at: AwareDatetime


class SupportEvidence(Contract):
    """A reviewed forecast comparison. The underlying policy verdict remains separate."""

    status: Literal["withheld", "retain", "recommend"]
    blockers: tuple[str, ...]
    series: int
    excluded_series: int
    rule_digest: Digest
    run_digest: Digest
    decision_digest: Digest
    plan: ForecastSupportPlan


def declaration(db: sqlite3.Connection, model_id: str) -> Declaration | None:
    """Distinguish legacy models from incomplete opt-ins, even before a first comparison."""
    names = db.execute("""SELECT name FROM sqlite_master WHERE name IN
        ('forecast_rules','forecast_pins','require_support')""").fetchall()
    if not names:
        return None
    if len(names) != 3:
        raise ValueError("Incomplete forecast support controls. Restore a verified workspace.")
    row = db.execute("SELECT payload FROM forecast_rules WHERE model=?", [model_id]).fetchone()
    pin = db.execute(
        "SELECT digest FROM forecast_pins WHERE operation=?", ["rule:" + model_id]
    ).fetchone()
    if not row and not pin:
        return None
    if row and pin:
        saved = Declaration.model_validate_json(row[0])
        if saved.rule.policy.model_id == model_id and saved.digest() == pin[0]:
            return saved
    raise ValueError("Invalid forecast support declaration. Restore a verified workspace.")


def declare(db: sqlite3.Connection, rule: ForecastSupportRule) -> None:
    """Install an additive rule. A pre-upgrade writer cannot commit a governed event."""
    model = rule.policy.model_id
    prior = declaration(db, model)
    if prior:
        if prior.rule != rule:
            raise ValueError("The forecast support rule is already frozen")
        return
    db.execute("""CREATE TABLE IF NOT EXISTS forecast_rules(
        model TEXT PRIMARY KEY, payload TEXT NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS forecast_pins(
        operation TEXT PRIMARY KEY, digest TEXT NOT NULL)""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS require_support BEFORE INSERT ON release_events
        WHEN EXISTS(SELECT 1 FROM forecast_rules WHERE model=coalesce(
            json_extract(NEW.payload,'$.candidate.model.model_id'),
            json_extract(NEW.payload,'$.active.model_id')))
        AND NOT EXISTS(SELECT 1 FROM forecast_pins WHERE operation=NEW.operation_id)
        BEGIN SELECT RAISE(ABORT,'Missing forecast support'); END""")
    # Only operations that actually predate the opt-in can omit support.
    db.execute(
        """INSERT INTO forecast_pins SELECT operation_id,'legacy' FROM release_events
        WHERE coalesce(json_extract(payload,'$.candidate.model.model_id'),
            json_extract(payload,'$.active.model_id'))=?""",
        [model],
    )
    record = Declaration(rule=rule, declared_at=datetime.now(UTC))
    db.execute("INSERT INTO forecast_rules VALUES(?,?)", (model, record.model_dump_json()))
    db.execute("INSERT INTO forecast_pins VALUES(?,?)", ("rule:" + model, record.digest()))
    if declaration(db, model) != record:
        raise ValueError("Forecast support declaration readback failed")


def assess(
    rule: ForecastSupportRule,
    plan: ForecastSupportPlan,
    run_digest: str,
    candidate: ForecastEvaluationRecord,
    reference: ForecastEvaluationRecord,
    decision: PromotionDecision,
    expected_plan: str,
    expected_decision: str,
) -> SupportEvidence:
    """Require the frozen design and recompute the paired bound and every blocker."""
    if (plan.min_series, plan.dependence, plan.series) != (
        rule.min_series,
        rule.dependence,
        rule.series,
    ):
        raise ValueError("Forecast support plan differs from its rule")
    review = review_forecast(
        plan,
        rule.policy,
        candidate,
        reference,
        decision,
        expected_plan=expected_plan,
        expected_decision=expected_decision,
    )
    return SupportEvidence(
        plan=plan,
        status=review.status,
        blockers=review.blockers,
        series=review.series,
        excluded_series=review.excluded_series,
        rule_digest=rule.digest(),
        run_digest=run_digest,
        decision_digest=review.decision_digest,
    )


def _recheck(db: sqlite3.Connection, saved: Declaration, receipt: ReleaseReceipt) -> None:
    """Bind the actual run to the declared design and both rescored artifacts."""
    evidence, release = receipt.support, receipt.candidate
    reference, decision = receipt.reference_evaluation, receipt.decision
    if not (
        evidence
        and release
        and decision
        and release.model.forecast
        and isinstance(release.evaluation, ForecastEvaluationRecord)
        and isinstance(reference, ForecastEvaluationRecord)
    ):
        raise ValueError("Missing forecast support evidence")
    candidate = release.evaluation
    row = db.execute(SAVED_RUN, [candidate.run_id]).fetchone()
    first = db.execute(
        "SELECT started_at FROM attempts WHERE run_id=? AND attempt=1", [candidate.run_id]
    ).fetchone()
    if not row or not first or datetime.fromisoformat(first[0]) <= saved.declared_at:
        raise ValueError("Forecast support requires a new run after declaration")
    original = db.execute(
        "SELECT payload,digest FROM run_inventories WHERE run_id=? AND attempt=?",
        (candidate.run_id, row[2]),
    ).fetchone()
    if not original:
        raise ValueError("Missing forecast support run inventory")
    inventory = AttemptInventory.model_validate_json(original[0])
    result = json.loads(row[3])
    rule = saved.rule
    if (
        inventory.digest() != original[1]
        or (inventory.run_id, inventory.binding, inventory.attempt) != row[:3]
        or canonical_digest({"run": inventory.result_digest, "evaluation": candidate.digest()})
        != release.release_id
        or canonical_digest(result) != evidence.run_digest
        or result["model_contract_digest"] != release.model.digest()
        or result["candidate"]["panel_digest"] != candidate.panel_digest
        or result["candidate"]["artifact_sha256"] != candidate.artifact_sha256
        or candidate.run_id != reference.run_id
        or release.model.forecast.digest() != rule.forecast_digest
        or release.model.dataset.digest() != rule.dataset_digest
        or BacktestPlan.model_validate(result["plan"]).digest() != rule.backtest_digest
        or evidence.plan.horizon != release.model.forecast.horizon
        or evidence
        != assess(
            rule,
            evidence.plan,
            evidence.run_digest,
            candidate,
            reference,
            decision,
            evidence.plan.digest(),
            evidence.decision_digest,
        )
        or receipt.activated != (evidence.status == "recommend")
    ):
        raise ValueError("Forecast support does not match the comparison")


def record(
    db: sqlite3.Connection,
    model: str,
    receipt: ReleaseReceipt,
    reviewed: str | None,
) -> None:
    """Recheck support under the generation lock, including predecessor eligibility."""
    saved = declaration(db, model)
    if not saved:
        if receipt.support or reviewed:
            raise ValueError("Missing forecast support rule")
        return
    if receipt.action == "comparison":
        _recheck(db, saved, receipt)
        if reviewed != receipt.digest():
            raise ValueError("Missing independently reviewed forecast support")
    else:
        if not receipt.active or not receipt.activated or receipt.support:
            raise ValueError("Invalid forecast support rollback")
        # The registry also verifies the original activation and its audit pin.
        prior = db.execute(
            """SELECT 1 FROM release_events
            WHERE json_extract(payload,'$.candidate.release_id')=?
            AND json_extract(payload,'$.activated')=1
            AND json_extract(payload,'$.support.rule_digest')=?""",
            (receipt.active.release_id, saved.rule.digest()),
        ).fetchone()
        if not prior:
            raise ValueError("Rollback requires prior forecast support")
    db.execute("INSERT INTO forecast_pins VALUES(?,?)", (receipt.operation_id, receipt.digest()))


def verify(db: sqlite3.Connection, receipt: ReleaseReceipt) -> None:
    """Read old receipts unchanged. A reviewed decision must retain its original pin."""
    release = receipt.candidate
    if release:
        model = release.model.model_id
    elif receipt.active:
        model = receipt.active.model_id
    else:
        raise ValueError("Missing release identity")
    saved = declaration(db, model)
    if not saved:
        if receipt.support:
            raise ValueError("Missing forecast support controls")
        return
    pin = db.execute(
        "SELECT digest FROM forecast_pins WHERE operation=?", [receipt.operation_id]
    ).fetchone()
    if pin == ("legacy",) and not receipt.support:
        return
    if not pin or pin[0] != receipt.digest():
        raise ValueError("Incomplete forecast support evidence")
    if receipt.action == "comparison":
        _recheck(db, saved, receipt)
