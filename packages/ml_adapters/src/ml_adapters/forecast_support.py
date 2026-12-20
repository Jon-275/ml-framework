"""An immutable forecast rule per model and transactional pins for its release evidence."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
from ml_contracts import (
    Contract,
    ForecastEvaluationRecord,
    GainEstimate,
    ModelContract,
    PromotionDecision,
    PromotionPolicy,
    canonical_digest,
)
from ml_contracts.base import Digest
from ml_contracts.promotion import ForecastSupportRule
from ml_framework.forecasting import (
    BacktestPlan,
    ForecastArtifact,
    backtest_windows,
    forecast_panel_digest,
    forecast_rows_digest,
    forecast_window,
)
from ml_framework.frozen_forecast import frozen_forecast
from ml_framework.promotion_evidence import ForecastSupportPlan, forecast_gain, review_forecast
from pydantic import AwareDatetime

from .artifacts import ArtifactStore
from .control import SAVED_RUN
from .forecast_predictions import ForecastStore
from .run_inventory import AttemptInventory
from .snapshots import SnapshotStore

if TYPE_CHECKING:
    from .registry import Release, ReleaseReceipt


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


def bind_plan(
    workspace: Path,
    rule: ForecastSupportRule,
    model: ModelContract,
    candidate: ForecastEvaluationRecord,
    backtest: BacktestPlan,
    frame: pd.DataFrame,
    reference_sha256: str,
) -> ForecastSupportPlan:
    """Bind the pair and rebuild the panel from the frozen source before rescoring."""
    spec = model.forecast
    if not spec:
        raise ValueError("The model requires forecast support")
    panel, grid, starts, excluded = backtest_windows(frame, model.dataset, spec, backtest)
    rows = (
        ForecastStore(workspace / "analytics.duckdb")
        .read(model.model_id, model.model_version, candidate.run_id)
        .sort_values(["cutoff", "unique_id", "ds"])
    )
    windows = []
    for start, fold in zip(starts, candidate.folds, strict=True):
        train, targets, cutoff, scales = forecast_window(panel, grid, start, spec, backtest)
        windows.append(
            (
                cutoff.to_pydatetime(),
                grid[start].to_pydatetime(),
                grid[start + spec.horizon - 1].to_pydatetime(),
            )
        )
        observed = rows[rows.cutoff == cutoff]
        if (
            list(observed.unique_id) != list(targets.unique_id)
            or list(observed.ds) != list(targets.ds)
            or list(observed.horizon_step) != list(range(1, spec.horizon + 1)) * len(scales)
            or list(observed.actual) != list(targets.y)
            or list(observed.scale) != list(observed.unique_id.map(scales))
            or {s.series_id: s.scale for s in fold.series} != scales
            or fold.training_rows != len(train)
        ):
            raise ValueError("Forecast support fold differs from snapshot")
    if (
        candidate.excluded_zero_scale_series != excluded
        or len(rows) != spec.horizon * len(starts) * panel.unique_id.nunique()
        or forecast_panel_digest(rows, model.dataset, spec, backtest, excluded)
        != candidate.panel_digest
    ):
        raise ValueError("Forecast support panel differs from saved run")
    return ForecastSupportPlan(
        policy_digest=rule.policy.digest(),
        series=rule.series,
        windows=tuple(windows),
        horizon=spec.horizon,
        min_series=rule.min_series,
        dependence=rule.dependence,
        candidate_sha256=candidate.artifact_sha256,
        reference_sha256=reference_sha256,
    )


def rescore(
    workspace: Path,
    candidate: ForecastEvaluationRecord,
    prediction_digest: str,
    model: ModelContract,
    source_evidence: ForecastEvaluationRecord,
    *,
    evaluated_at: datetime | None = None,
    predict: Callable[
        [ForecastArtifact, pd.Timestamp, int], tuple[pd.DataFrame, int]
    ] = frozen_forecast,
) -> tuple[ForecastEvaluationRecord, pd.Series]:
    """Re-score forecast bundle ``artifact`` on the candidate's exact forecast panel.

    Returns:
        The evaluation record and each series' mean scaled error, by series id.

    Raises:
        ValueError: the bundle is incompatible or cannot cover the panel.
    """
    artifact = source_evidence.artifact_sha256
    bundle = ArtifactStore(workspace / "artifacts").load_object_trusted(artifact)
    if (
        not isinstance(bundle, ForecastArtifact)
        or model.forecast is None
        or bundle.forecast.digest() != model.forecast.digest()
    ):
        raise ValueError("incumbent forecast contract/bundle is incompatible")
    if len(bundle.models) != len(bundle.cutoffs) or len(source_evidence.folds) != len(
        bundle.models
    ):
        raise ValueError("invalid forecast origin bundle metadata")
    rows = ForecastStore(workspace / "analytics.duckdb").read(
        model.model_id, model.model_version, candidate.run_id
    )
    if forecast_rows_digest(rows) != prediction_digest:
        raise ValueError("Forecast panel changed during rescoring")
    data = candidate.model_dump(mode="json")
    all_errors = []
    for fold_data, fold in zip(data["folds"], candidate.folds, strict=True):
        origin = pd.Timestamp(fold.cutoff)
        observed = rows[rows.cutoff == origin]
        predictions, index = predict(bundle, origin, model.forecast.horizon)
        merged = observed.merge(
            predictions,
            on=["unique_id", "ds"],
            suffixes=("_candidate", ""),
            how="left",
            validate="one_to_one",
        )
        if len(predictions) != len(observed) or merged.prediction.isna().any():
            raise ValueError("incumbent cannot cover candidate forecast panel")
        merged["error"] = np.abs(merged.actual - merged.prediction) / merged.scale
        all_errors.append(merged[["unique_id", "error"]])
        fold_data["trained_through"] = bundle.cutoffs[index].isoformat()
        fold_data["training_rows"] = source_evidence.folds[index].training_rows
        for item in fold_data["series"]:
            item["mase"] = float(merged[merged.unique_id == item["series_id"]].error.mean())
    per_series = pd.concat(all_errors).groupby("unique_id").error.mean().sort_index()
    data["score"] = float(per_series.mean())
    data["artifact_sha256"] = artifact
    data["evaluated_at"] = (evaluated_at or datetime.now(UTC)).isoformat()
    return ForecastEvaluationRecord.model_validate_json(json.dumps(data)), per_series


def paired_gain(
    policy: PromotionPolicy,
    candidate: ForecastEvaluationRecord,
    candidate_errors: pd.Series,
    reference: ForecastEvaluationRecord,
    reference_errors: pd.Series,
) -> GainEstimate | None:
    """Bootstrap the same ordered series from both frozen models."""
    if list(candidate_errors.index) != list(reference_errors.index):
        raise ValueError("candidate and incumbent forecast different series")
    return forecast_gain(
        policy,
        candidate_errors.to_numpy(dtype=np.float64),
        reference_errors.to_numpy(dtype=np.float64),
        candidate.expected_rows,
        {
            "panel": candidate.panel_digest,
            "candidate": candidate.artifact_sha256,
            "reference": reference.artifact_sha256,
        },
    )


def _reproduce(
    workspace: Path,
    rule: ForecastSupportRule,
    receipt: ReleaseReceipt,
    incumbent: Release | None,
    result: dict[str, object],
) -> None:
    """Independently reopen the actual panel and pair under the registry lock."""
    release, reference, decision = receipt.candidate, receipt.reference_evaluation, receipt.decision
    if not (
        release and decision and receipt.support and isinstance(reference, ForecastEvaluationRecord)
    ):
        raise ValueError("Missing forecast pair")
    model = release.model
    manifest, frame = SnapshotStore(workspace / "snapshots").load(release.snapshot_id)
    candidate = ForecastEvaluationRecord.model_validate_json(json.dumps(result["candidate"]))
    source = (
        incumbent.evaluation
        if incumbent
        else ForecastEvaluationRecord.model_validate_json(json.dumps(result["baseline"]))
    )
    digest = result["prediction_digest"]
    if (
        not isinstance(source, ForecastEvaluationRecord)
        or not isinstance(digest, str)
        or manifest.digest() != result["snapshot_manifest_digest"]
        or manifest.spec.digest() != model.dataset.digest()
        or source.artifact_sha256 != reference.artifact_sha256
        or candidate.run_id != release.evaluation.run_id
        or bind_plan(
            workspace,
            rule,
            model,
            candidate,
            BacktestPlan.model_validate(result["plan"]),
            frame,
            source.artifact_sha256,
        )
        != receipt.support.plan
    ):
        raise ValueError("Mismatched forecast pair or panel")
    evaluated, left = rescore(
        workspace, candidate, digest, model, candidate, evaluated_at=release.evaluation.evaluated_at
    )
    comparator, right = rescore(
        workspace, candidate, digest, model, source, evaluated_at=reference.evaluated_at
    )
    if (
        evaluated != release.evaluation
        or comparator != reference
        or paired_gain(rule.policy, evaluated, left, comparator, right) != decision.gain
    ):
        raise ValueError("Recomputed forecast pair differs from submitted evidence")


def _recheck(
    db: sqlite3.Connection, saved: Declaration, receipt: ReleaseReceipt
) -> dict[str, object]:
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
    return dict(result)


def record(
    db: sqlite3.Connection,
    model: str,
    receipt: ReleaseReceipt,
    reviewed: str | None,
    workspace: Path,
    incumbent: Release | None,
) -> None:
    """Recheck support under the generation lock, including predecessor eligibility."""
    saved = declaration(db, model)
    if not saved:
        if receipt.support or reviewed:
            raise ValueError("Missing forecast support rule")
        return
    if receipt.action == "comparison":
        result = _recheck(db, saved, receipt)
        if reviewed != receipt.digest():
            raise ValueError("Missing independently reviewed forecast support")
        _reproduce(workspace, saved.rule, receipt, incumbent, result)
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
