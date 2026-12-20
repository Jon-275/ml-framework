"""Verified incumbent comparison, atomic activation and idempotent predecessor rollback."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from ml_adapters import authority, forecast_support
from ml_adapters.artifacts import ArtifactStore
from ml_adapters.control import LeaseFence, RunJournal, coordinator_lock, model_job_lock
from ml_adapters.forecast_predictions import ForecastStore
from ml_adapters.predictions import PredictionStore
from ml_adapters.registry import (
    ActiveModel,
    Release,
    ReleaseReceipt,
    ReleaseRegistry,
    ReservedReview,
    UndefinedReview,
)
from ml_adapters.snapshots import SnapshotStore
from ml_adapters.tabular import TabularStore
from ml_contracts import (
    EvaluationRecord,
    ForecastEvaluationRecord,
    GainEstimate,
    ModelContract,
    PromotionDecision,
    PromotionPolicy,
    assess_candidate,
    canonical_digest,
)
from ml_contracts.promotion import ForecastDependence, ForecastSupportRule
from ml_framework.algorithms import Classifier, probabilities
from ml_framework.data import (
    DatasetSplit,
    keys,
    require_temporal_times,
    split_dataset,
    table_digest,
)
from ml_framework.forecasting import (
    BacktestPlan,
    ForecastArtifact,
    backtest_windows,
    forecast_panel_digest,
    forecast_rows_digest,
    forecast_window,
)
from ml_framework.frozen_forecast import frozen_forecast
from ml_framework.outputs import prediction_digest
from ml_framework.promotion_evidence import ForecastSupportPlan, entity_keys
from ml_framework.tabular import Regressor, regression_values
from ml_framework.tabular_outputs import tabular_digest
from pydantic import JsonValue

from .forecast_runner import ForecastRunResult, forecast_runtime_digest
from .promotion_evidence import forecast_gain, score, tabular_gain
from .runner import RunResult, is_fresh_factory_run, runtime_digest
from .tabular_runner import TabularRunResult

Result = RunResult | ForecastRunResult | TabularRunResult
Evidence = EvaluationRecord | ForecastEvaluationRecord


class FrozenReferenceMismatch(ValueError):
    """The comparison requires different baseline bytes than the contract pins."""


class TrainingEntityOverlap(ValueError):
    """The active model trained on a candidate validation entity."""


def completed_run(workspace: Path, run_id: str) -> Result:
    """The stored result of succeeded run ``run_id``, as its own result type.

    Raises:
        ValueError: the run has not succeeded.
    """
    payload = RunJournal(workspace / "control.sqlite").completed(run_id)
    kind = json.loads(payload).get("kind")
    if kind == "forecast-run":
        return ForecastRunResult.model_validate_json(payload)
    if kind == "tabular-run":
        return TabularRunResult.model_validate_json(payload)
    return RunResult.model_validate_json(payload)


def _verified_run(
    workspace: Path, model: ModelContract, policy: PromotionPolicy, run_id: str
) -> tuple[Result, pd.DataFrame]:
    """Run ``run_id``'s result and snapshot frame, after verifying all its evidence.

    Raises:
        ValueError: the run, its lineage, outputs or artifacts do not match.
    """
    result = completed_run(workspace, run_id)
    expected_runtime = (
        forecast_runtime_digest() if model.algorithm.task == "forecasting" else runtime_digest()
    )
    if (
        result.model_contract_digest != model.digest()
        or result.runtime_digest != expected_runtime
        or result.model_id != policy.model_id
        or result.run_id != run_id
        or result.model_version != model.model_version
        or model.algorithm.task != policy.task
        or model.promotion_policy_ref not in (None, policy.policy_id)
        or model.lifecycle == "paused"
    ):
        raise ValueError("completed run does not match model, policy or current runtime")
    if result.candidate is None or result.baseline is None:
        raise ValueError("unlabeled clustering cannot be accuracy-promoted")
    if result.candidate.policy_digest != policy.digest():
        raise ValueError("completed evaluation policy does not match supplied policy")
    manifest, frame = SnapshotStore(workspace / "snapshots").load(result.snapshot.snapshot_id)
    if (
        manifest.digest() != result.snapshot_manifest_digest
        or manifest.spec.digest() != model.dataset.digest()
    ):
        raise ValueError("run snapshot lineage does not match saved evidence")
    if any(
        record.model_id != model.model_id
        or record.run_id != run_id
        or record.task != model.algorithm.task
        or record.policy_digest != policy.digest()
        for record in (result.candidate, result.baseline)
    ):
        raise ValueError("mixed run/model/policy evaluation evidence")
    if not isinstance(result, ForecastRunResult):
        split = split_dataset(frame, model.dataset)
        expected_panel = canonical_digest(
            {
                "rows": table_digest(split.validation, manifest.spec),
                "split": split.digest,
                "role": "validation",
            }
        )
        if (
            result.split_digest != split.digest
            or result.validation_rows != len(split.validation)
            or any(
                record.panel_digest != expected_panel
                or record.expected_rows != len(split.validation)
                for record in (result.candidate, result.baseline)
            )
        ):
            raise ValueError("evaluation panel does not match snapshot split")
        if (
            result.artifact_sha256 != result.candidate.artifact_sha256
            or result.baseline_sha256 != result.baseline.artifact_sha256
        ):
            raise ValueError("run artifact fields disagree with evaluation evidence")
    artifacts = ArtifactStore(workspace / "artifacts")
    artifacts.verify(result.candidate.artifact_sha256)
    artifacts.verify(result.baseline.artifact_sha256)
    if isinstance(result, ForecastRunResult):
        rows = ForecastStore(workspace / "analytics.duckdb").read(
            result.model_id, result.model_version, run_id
        )
        digest = forecast_rows_digest(rows)
    elif isinstance(result, RunResult):
        rows = PredictionStore(workspace / "analytics.duckdb").read(
            result.model_id, result.model_version, run_id
        )
        digest = prediction_digest(rows)
    else:
        rows = TabularStore(workspace / "analytics.duckdb", "regression").read(
            result.model_id, result.model_version, run_id
        )
        digest = tabular_digest(rows, "regression")
    if len(rows) != result.prediction_rows or digest != result.prediction_digest:
        raise ValueError("run predictions do not match recorded evidence")
    return result, frame


def freeze_reference(
    workspace: Path, model: ModelContract, policy: PromotionPolicy, run_id: str
) -> ModelContract:
    """Copy a reviewed draft with its verified reference pinned for a separate local run.

    This selects the exact baseline bytes. It never promotes the draft or grants
    production authority. Review the returned model before training a new candidate.
    """
    model = ModelContract.model_validate_json(model.model_dump_json())
    policy = PromotionPolicy.model_validate_json(policy.model_dump_json())
    if model.lifecycle != "draft" or model.promotion_policy_ref != policy.policy_id:
        raise ValueError("Freeze a draft with an explicit matching promotion policy.")
    with model_job_lock(workspace), coordinator_lock(workspace):
        result, _ = _verified_run(workspace, model, policy, run_id)
        assert result.baseline is not None
        return ModelContract.model_validate(
            {
                **model.model_dump(),
                "lifecycle": "development",
                "baseline_artifact_ref": "sha256:" + result.baseline.artifact_sha256,
            }
        )


def _tabular_evidence(
    workspace: Path,
    model: ModelContract,
    template: EvaluationRecord,
    split: DatasetSplit,
    artifact: str,
    incumbent: Release | None = None,
) -> tuple[EvaluationRecord, np.ndarray, np.ndarray]:
    """Re-score ``artifact`` on the candidate's validation panel, with its per-row values.

    Returns:
        The evaluation record, the panel's outcomes and the artifact's
        probabilities (classification) or predictions (regression), row by row.

    Raises:
        ValueError: incompatible incumbent, overlapping training data or invalid chronology.
    """
    if incumbent:
        if (
            incumbent.model.dataset.digest() != model.dataset.digest()
            or incumbent.model.algorithm.task != model.algorithm.task
        ):
            raise ValueError("incumbent dataset/task is incompatible")
        _, old_frame = SnapshotStore(workspace / "snapshots").load(incumbent.snapshot_id)
        old_split = split_dataset(old_frame, incumbent.model.dataset)
        if model.dataset.split.strategy == "entity":
            columns = model.dataset.entity_columns
            trained = set(entity_keys(old_split.train, columns) or ())
            if trained.intersection(entity_keys(split.validation, columns) or ()):
                raise TrainingEntityOverlap(
                    "incumbent training entities overlap candidate validation"
                )
        if set(keys(old_split.train, model.dataset)) & set(keys(split.validation, model.dataset)):
            raise ValueError("incumbent training overlaps candidate validation")
        if model.dataset.split.strategy == "temporal":
            time = model.dataset.time_column
            assert time is not None
            if old_split.train[time].max() >= split.validation[time].min():
                raise ValueError("incumbent trained after the new validation period began")
        elif model.dataset.split.strategy == "ordered":
            key = model.dataset.primary_key[0]
            if old_split.train[key].max() >= split.validation[key].min():
                raise ValueError("incumbent source sequence follows the validation start")
        trained_through = (
            incumbent.evaluation.trained_through
            if isinstance(incumbent.evaluation, EvaluationRecord)
            else template.trained_through
        )
    else:
        trained_through = template.trained_through
    loaded = ArtifactStore(workspace / "artifacts").load_object_trusted(artifact)
    assert model.dataset.target is not None
    X = split.validation[list(model.dataset.features)]
    y = np.asarray(split.validation[model.dataset.target], dtype=np.float64)
    values = np.asarray(
        probabilities(cast(Classifier, loaded), X)
        if model.algorithm.task == "classification"
        else regression_values(cast(Regressor, loaded), X),
        dtype=np.float64,
    )
    record = EvaluationRecord.model_validate(
        {
            **template.model_dump(),
            "artifact_sha256": artifact,
            "score": score(template.metric, y, values),
            "trained_through": trained_through,
            "evaluated_at": datetime.now(UTC),
        }
    )
    return record, y, values


def require_forecast_support(
    workspace: Path,
    model: ModelContract,
    policy: PromotionPolicy,
    plan: BacktestPlan,
    *,
    series: tuple[str, ...],
    min_series: int,
    dependence: ForecastDependence,
) -> ForecastSupportRule:
    """Permanently require this support design for new switches under the model ID.

    Stop old writers and call before training. Repeating the same declaration is safe.
    Earlier releases remain readable, but cannot be rollback targets.
    """
    model = ModelContract.model_validate(model)
    if (
        not model.forecast
        or model.model_id != policy.model_id
        or model.promotion_policy_ref != policy.policy_id
    ):
        raise ValueError("Forecast support requires a matching model and policy")
    rule = ForecastSupportRule(
        policy=policy,
        series=series,
        min_series=min_series,
        dependence=dependence,
        forecast_digest=model.forecast.digest(),
        dataset_digest=model.dataset.digest(),
        backtest_digest=plan.digest(),
    )
    with model_job_lock(workspace), coordinator_lock(workspace):
        with RunJournal(workspace / "control.sqlite")._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            forecast_support.declare(db, rule)
    return rule


def _support_plan(
    workspace: Path,
    rule: ForecastSupportRule,
    model: ModelContract,
    result: Result,
    frame: pd.DataFrame,
    incumbent: Release | None,
) -> ForecastSupportPlan:
    """Bind the pair and rebuild the panel from the frozen source before rescoring."""
    spec = model.forecast
    if not isinstance(result, ForecastRunResult) or not spec:
        raise ValueError("The model requires forecast support")
    panel, grid, starts, excluded = backtest_windows(frame, model.dataset, spec, result.plan)
    rows = (
        ForecastStore(workspace / "analytics.duckdb")
        .read(result.model_id, result.model_version, result.run_id)
        .sort_values(["cutoff", "unique_id", "ds"])
    )
    windows = []
    for start, fold in zip(starts, result.candidate.folds, strict=True):
        train, targets, cutoff, scales = forecast_window(panel, grid, start, spec, result.plan)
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
        result.candidate.excluded_zero_scale_series != excluded
        or len(rows) != spec.horizon * len(starts) * panel.unique_id.nunique()
        or forecast_panel_digest(rows, model.dataset, spec, result.plan, excluded)
        != result.candidate.panel_digest
    ):
        raise ValueError("Forecast support panel differs from saved run")
    return ForecastSupportPlan(
        policy_digest=rule.policy.digest(),
        series=rule.series,
        windows=tuple(windows),
        horizon=spec.horizon,
        min_series=rule.min_series,
        dependence=rule.dependence,
        candidate_sha256=result.candidate.artifact_sha256,
        reference_sha256=incumbent.artifact_sha256
        if incumbent
        else result.baseline.artifact_sha256,
    )


def _forecast_evidence(
    workspace: Path,
    result: ForecastRunResult,
    model: ModelContract,
    artifact: str,
    source_evidence: ForecastEvaluationRecord,
) -> tuple[ForecastEvaluationRecord, pd.Series]:
    """Re-score forecast bundle ``artifact`` on the candidate's exact forecast panel.

    Returns:
        The evaluation record and each series' mean scaled error, by series id.

    Raises:
        ValueError: the bundle is incompatible or cannot cover the panel.
    """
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
        result.model_id, result.model_version, result.run_id
    )
    if forecast_rows_digest(rows) != result.prediction_digest:
        raise ValueError("Forecast panel changed during rescoring")
    data = result.candidate.model_dump(mode="json")
    all_errors = []
    for fold_data, fold in zip(data["folds"], result.candidate.folds, strict=True):
        origin = pd.Timestamp(fold.cutoff)
        observed = rows[rows.cutoff == origin]
        predictions, index = frozen_forecast(bundle, origin, model.forecast.horizon)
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
    data["evaluated_at"] = datetime.now(UTC).isoformat()
    return ForecastEvaluationRecord.model_validate_json(json.dumps(data)), per_series


def _seed_material(candidate: Evidence, reference: Evidence) -> JsonValue:
    """What seeds the comparison's bootstrap: the panel and the two artifacts compared."""
    return {
        "panel": candidate.panel_digest,
        "candidate": candidate.artifact_sha256,
        "reference": reference.artifact_sha256,
    }


@dataclass(frozen=True)
class _Comparison:
    """A rescored pair and its uncertainty, without release or write authority."""

    candidate: Evidence
    reference: Evidence
    gain: GainEstimate | None

    def decide(self, policy: PromotionPolicy) -> PromotionDecision:
        """Apply the shared policy only after both sides have been verified."""
        return assess_candidate(
            policy, self.candidate, self.reference, decided_at=datetime.now(UTC), gain=self.gain
        )


def _validation_evidence(
    workspace: Path,
    model: ModelContract,
    policy: PromotionPolicy,
    result: Result,
    frame: pd.DataFrame,
    incumbent: Release | None,
) -> tuple[_Comparison, DatasetSplit | None]:
    """Verify the frozen reference and reconstruct the pair on the validation panel."""
    split: DatasetSplit | None = None
    tested = policy.schema_version == "0.2.0" and policy.mode == "automatic"
    if tested:
        assert result.baseline is not None
        expected = (
            incumbent.model.activation_baseline() if incumbent else result.baseline.artifact_sha256
        )
        if model.activation_baseline() != expected:
            raise FrozenReferenceMismatch(
                "Activation blocked. Frozen baseline does not match the reference."
            )
    if incumbent and (
        incumbent.model.dataset.digest() != model.dataset.digest()
        or incumbent.model.algorithm.task != model.algorithm.task
    ):
        raise ValueError("incumbent schema/task does not match candidate")
    assert result.candidate is not None and result.baseline is not None
    candidate: Evidence
    reference: Evidence
    gain: GainEstimate | None = None
    if isinstance(result, ForecastRunResult):
        candidate, candidate_errors = _forecast_evidence(
            workspace, result, model, result.candidate.artifact_sha256, result.candidate
        )
        source = incumbent.evaluation if incumbent else result.baseline
        if not isinstance(source, ForecastEvaluationRecord):
            raise ValueError("incumbent is not forecast evidence")
        reference, reference_errors = _forecast_evidence(
            workspace,
            result,
            model,
            incumbent.artifact_sha256 if incumbent else result.baseline.artifact_sha256,
            source,
        )
        if tested:
            if list(candidate_errors.index) != list(reference_errors.index):
                raise ValueError("candidate and incumbent forecast different series")
            gain = forecast_gain(
                policy,
                candidate_errors.to_numpy(dtype=np.float64),
                reference_errors.to_numpy(dtype=np.float64),
                candidate.expected_rows,
                _seed_material(candidate, reference),
            )
    else:
        if not isinstance(result.candidate, EvaluationRecord) or not isinstance(
            result.baseline, EvaluationRecord
        ):
            raise ValueError("invalid tabular evidence")
        split = split_dataset(frame, model.dataset)
        candidate, observed, candidate_values = _tabular_evidence(
            workspace, model, result.candidate, split, result.candidate.artifact_sha256
        )
        reference, _, reference_values = _tabular_evidence(
            workspace,
            model,
            result.candidate,
            split,
            incumbent.artifact_sha256 if incumbent else result.baseline.artifact_sha256,
            incumbent,
        )
        if tested:
            gain = tabular_gain(
                policy,
                observed,
                candidate_values,
                reference_values,
                _seed_material(candidate, reference),
                entities=entity_keys(split.validation, model.dataset.entity_columns),
            )
    if not np.isclose(candidate.score, result.candidate.score, rtol=1e-10, atol=1e-12):
        raise ValueError("saved candidate metric does not match recomputed score")
    if incumbent is None and not np.isclose(
        reference.score, result.baseline.score, rtol=1e-10, atol=1e-12
    ):
        raise ValueError("saved baseline metric does not match recomputed score")
    return _Comparison(candidate, reference, gain), split


def _reserved_evidence(
    workspace: Path,
    model: ModelContract,
    policy: PromotionPolicy,
    split: DatasetSplit,
    candidate: EvaluationRecord,
    reference: EvaluationRecord,
    incumbent: Release | None,
) -> tuple[_Comparison | UndefinedReview, tuple[str, ...]]:
    """Collect scores and membership without committing any reserved observations."""
    spec = model.dataset
    frame = split.test
    require_temporal_times(frame, spec)
    row_keys = keys(frame, spec)
    if incumbent:
        _, old_frame = SnapshotStore(workspace / "snapshots").load(incumbent.snapshot_id)
        old = split_dataset(old_frame, spec)
        seen = set(keys(old.train, spec)) | set(keys(old.validation, spec))
        if seen.intersection(row_keys):
            raise ValueError("Reserved panel overlaps incumbent development data")
        if spec.split.strategy in ("temporal", "ordered"):
            axis = spec.time_column if spec.split.strategy == "temporal" else spec.primary_key[0]
            assert axis is not None
            if old.validation[axis].max() >= frame[axis].min():
                raise ValueError("Reserved observations must follow incumbent validation")
    if spec.split.strategy in ("random", "entity") and spec.entity_columns:
        reserved = set(entity_keys(frame, spec.entity_columns) or ())
        prior = [split.train, split.validation]
        if incumbent:
            prior.extend((old.train, old.validation))
        if any(
            reserved.intersection(entity_keys(rows, spec.entity_columns) or ()) for rows in prior
        ):
            raise ValueError("Reserved entities overlap development. Use an entity split.")
    claims = tuple(canonical_digest([spec.dataset_id, k]) for k in row_keys)
    panel = canonical_digest(
        {"role": "reserved", "split": split.digest, "rows": table_digest(frame, spec)}
    )
    if model.algorithm.task == "classification" and frame[spec.target].nunique() < 2:
        return UndefinedReview(
            rows=len(frame), panel_digest=panel, membership=canonical_digest([*sorted(claims)])
        ), claims
    audit = replace(split, validation=frame)

    def rescore(record: EvaluationRecord) -> tuple[EvaluationRecord, np.ndarray, np.ndarray]:
        """Bind the score to the reserved population and actual observation window."""
        metadata = record.model_dump()
        metadata.update(
            panel_digest=panel,
            expected_rows=len(frame),
            predicted_rows=len(frame),
            evaluated_at=datetime.now(UTC),
        )
        if spec.time_column:
            metadata.update(
                evaluation_start=frame[spec.time_column].min().to_pydatetime(),
                evaluation_end=frame[spec.time_column].max().to_pydatetime(),
            )
        return _tabular_evidence(
            workspace,
            model,
            EvaluationRecord.model_validate(metadata),
            audit,
            record.artifact_sha256,
        )

    challenger, y, values = rescore(candidate)
    baseline, _, other = rescore(reference)
    gain = tabular_gain(
        policy,
        y,
        values,
        other,
        _seed_material(challenger, baseline),
        entities=entity_keys(frame, spec.entity_columns),
    )
    return _Comparison(challenger, baseline, gain), claims


def _reserved_review(
    workspace: Path,
    model: ModelContract,
    policy: PromotionPolicy,
    split: DatasetSplit,
    candidate: EvaluationRecord,
    reference: EvaluationRecord,
    incumbent: Release | None,
) -> tuple[ReservedReview | UndefinedReview, tuple[str, ...]]:
    """Test unchanged artifacts once on the reserved rows after validation succeeds."""
    comparison, claims = _reserved_evidence(
        workspace, model, policy, split, candidate, reference, incumbent
    )
    if isinstance(comparison, UndefinedReview):
        return comparison, claims
    assert isinstance(comparison.candidate, EvaluationRecord)
    assert isinstance(comparison.reference, EvaluationRecord)
    return ReservedReview(
        candidate=comparison.candidate,
        reference=comparison.reference,
        decision=comparison.decide(policy),
        membership=canonical_digest([*sorted(claims)]),
    ), claims


def _review_promotion(
    workspace: Path,
    model: ModelContract,
    policy: PromotionPolicy,
    result: Result,
    frame: pd.DataFrame,
    operation_id: str,
    active: ActiveModel | None,
    incumbent: Release | None,
) -> tuple[ReleaseReceipt, tuple[str, ...], str | None]:
    """Propose a receipt and claims under the caller's locks after authority checks.

    Only promote_run submits this proposal to the registry. A positive decision
    here cannot spend approval, consume a panel or change the active generation.
    """
    with RunJournal(workspace / "control.sqlite")._connect() as db:
        db.execute("BEGIN")
        saved = forecast_support.declaration(db, model.model_id)
    plan = _support_plan(workspace, saved.rule, model, result, frame, incumbent) if saved else None
    plan_digest = plan.digest() if plan else None
    validation, split = _validation_evidence(workspace, model, policy, result, frame, incumbent)
    candidate, reference = validation.candidate, validation.reference
    decision = validation.decide(policy)
    release_id = canonical_digest({"run": result.digest(), "evaluation": candidate.digest()})
    release = Release(
        release_id=release_id,
        model=model,
        snapshot_id=result.snapshot.snapshot_id,
        artifact_sha256=candidate.artifact_sha256,
        evaluation=candidate,
        serving_mode="frozen-origin-selector-v1"
        if model.algorithm.task == "forecasting"
        else "frozen-tabular",
    )
    activated = decision.status == "eligible"
    support = None
    if saved:
        assert plan and plan_digest
        assert isinstance(candidate, ForecastEvaluationRecord)
        assert isinstance(reference, ForecastEvaluationRecord)
        support = forecast_support.assess(
            saved.rule,
            plan,
            canonical_digest(result.model_dump(mode="json")),
            candidate,
            reference,
            decision,
            plan_digest,
            decision.digest(),
        )
        activated = support.status == "recommend"
    holdout = None
    claims: tuple[str, ...] = ()
    if activated and model.lifecycle == "active" and isinstance(candidate, EvaluationRecord):
        assert isinstance(reference, EvaluationRecord) and split is not None
        holdout, claims = _reserved_review(
            workspace, model, policy, split, candidate, reference, incumbent
        )
        activated = holdout.decision.status == "eligible"
    after = (
        ActiveModel(
            model_id=model.model_id,
            generation=(active.generation if active else 0) + 1,
            release_id=release_id,
            predecessor_id=active.release_id if active else None,
        )
        if activated
        else active
    )
    receipt = ReleaseReceipt(
        operation_id=operation_id,
        action="comparison",
        decision=decision,
        active=after,
        activated=activated,
        candidate=release,
        reference_evaluation=reference,
        holdout=holdout,
        support=support,
    )
    return receipt, claims, receipt.digest() if support else None


def proposed_change(
    workspace: Path, model: ModelContract, operation: str, run_id: str | None = None
) -> authority.Change:
    """Review one saved comparison or, without a run ID, the incumbent's predecessor."""
    registry = ReleaseRegistry(workspace / "control.sqlite")
    with registry.journal._connect() as db:
        db.execute("BEGIN")
        change = authority.proposal(db, model, operation, runtime_digest(), run_id)
        authority.verify_history(db, workspace, change)
        if run_id is None and change.current and change.current[2]:
            prior = registry.authorized_release(model.model_id, change.current[2], conn=db)
            if prior.model != model or prior.artifact_sha256 != change.artifact:
                raise ValueError("Wrong predecessor")
        return change


def _permission(
    registry: ReleaseRegistry,
    model: ModelContract,
    operation: str,
    run_id: str | None,
    reviewer: str | None,
) -> authority.Change | None:
    """Check enrollment and authority before touching the reserved outcomes or loading models."""
    with registry.journal._connect() as db:
        db.execute("BEGIN")
        if not authority.enrolled(db, model.model_id):
            if reviewer is not None:
                raise ValueError("Model is not enrolled")
            return None
        change = authority.proposal(db, model, operation, runtime_digest(), run_id)
        authority.check(db, change, reviewer)
        authority.verify_history(db, registry.journal.database.parent, change)
        return change


def promote_run(
    workspace: Path,
    model: ModelContract,
    policy: PromotionPolicy,
    run_id: str,
    operation_id: str | None = None,
    *,
    fence: LeaseFence | None = None,
    reviewer: str | None = None,
) -> ReleaseReceipt:
    """Compare completed run ``run_id`` with the active release and activate it if better.

    The comparison re-verifies the run's evidence and scores the incumbent on
    the candidate's exact panel. Under a 0.2.0 policy only a candidate that
    passes the D3 promotion test activates: enough events, and a paired
    bootstrap lower bound of the gain above zero and at least the minimum
    improvement (see :mod:`ml_contracts.promotion`). A 0.1.0 policy is
    ``blocked`` (``policy_outdated``) and activates nothing.
    A declared forecast support rule can withhold an eligible comparison.
    Inspect receipt.support and receipt.activated before reporting a switch.
    The decision, release and any activation commit in one registry
    transaction, idempotently under ``operation_id``.

    Args:
        workspace: The automation workspace.
        model: The model contract the run trained.
        policy: The promotion policy to decide with.
        run_id: The completed run to promote.
        operation_id: Idempotency key; defaults to ``run_id``.
        reviewer: Operator-verified reviewer alias for an enrolled model.
        fence: The scheduler lease this promotion runs under. The activation
            write commits only while that lease generation is current; a
            manual ``activate`` holds no lease and passes ``None``.

    Raises:
        StaleLeaseError: ``fence`` is no longer current (checked before the
            comparison and again inside the activation transaction); nothing
            is written.
        ValueError: the run, its evidence or the incumbent does not verify.
    """
    model = ModelContract.model_validate_json(model.model_dump_json())
    policy = PromotionPolicy.model_validate_json(policy.model_dump_json())
    operation_id = operation_id or run_id
    with model_job_lock(workspace), coordinator_lock(workspace):
        registry = ReleaseRegistry(workspace / "control.sqlite")
        if fence is not None:
            registry.check_fence(fence)  # fail fast; apply re-checks in its transaction
        if policy.mode == "automatic" and policy.schema_version == "0.2.0":
            model.activation_baseline()
        result = completed_run(workspace, run_id)
        # A factory plug-in run is rebuilt on every attempt, so its result (its
        # evaluation time, at least) differs between attempts. Its promotion is
        # bound to the run id instead: a retry under the same operation (after
        # a worker restart) replays the committed receipt.
        rebuilt = isinstance(result, RunResult | TabularRunResult) and (
            result.not_reusable == "factory_plugin"
        )
        binding = canonical_digest(
            {
                # A compared factory run is never rebuilt under its run id
                # (runner.promoted), so its result digest is stable and is bound
                # here with the run id: a receipt cannot be replayed for a
                # result other than the one it decided on.
                "run": {"factory_plugin_run": run_id, "result": result.digest()}
                if rebuilt
                else result.digest(),
                "model": model.digest(),
                "policy": policy.digest(),
                "action": "promote",
            }
        )
        previous = registry.receipt(operation_id, binding)
        change = None if previous else _permission(registry, model, operation_id, run_id, reviewer)
        verified, frame = _verified_run(workspace, model, policy, run_id)
        if verified != result:
            raise ValueError("Run changed during review")
        # A factory plug-in run's evidence counts only fresh from this process;
        # a committed operation on it is replayed from its receipt below.
        if (
            previous is None
            and isinstance(result, RunResult | TabularRunResult)
            and result.not_reusable == "factory_plugin"
            and not is_fresh_factory_run(workspace, run_id, result.artifact_sha256)
        ):
            if registry.promoted_run(model.model_id, run_id):
                raise ValueError(
                    f"run {run_id} was built by a factory= plug-in and has already been"
                    " compared (its decision stands); retrain it under a new run id to"
                    " compare again"
                )
            raise ValueError(
                "run was built by a factory= plug-in (not_reusable: factory_plugin); its"
                " evidence promotes only from the process that produced it, so run it again"
                " under a new run id to promote"
            )
        if previous:
            if previous.reference_evaluation:
                ArtifactStore(workspace / "artifacts").verify(
                    previous.reference_evaluation.artifact_sha256
                )
            return previous
        active = registry.active(model.model_id)
        incumbent = (
            registry.authorized_release(model.model_id, active.release_id) if active else None
        )
        receipt, claims, reviewed_support = _review_promotion(
            workspace, model, policy, result, frame, operation_id, active, incumbent
        )
        return registry._commit(
            receipt,
            binding,
            active,
            fence=fence,
            policy=policy,
            recomputed=True,
            reviewed_support=reviewed_support,
            claims=claims,
            runtime=runtime_digest,
            change=change,
            reviewer=reviewer,
        )


def rollback(
    workspace: Path,
    model_id: str,
    operation_id: str,
    *,
    fence: LeaseFence | None = None,
    reviewer: str | None = None,
) -> ReleaseReceipt:
    """Restore the predecessor of ``model_id``'s active release, idempotently.

    Args:
        workspace: The automation workspace.
        model_id: The model to roll back.
        operation_id: Idempotency key: a repeat returns the first receipt.
        fence: The scheduler lease the rollback runs under, if any; the write
            then commits only while that lease generation is current.

    Raises:
        StaleLeaseError: ``fence`` is no longer current; nothing is written.
        ValueError: the active release has no predecessor, or it does not load.
    """
    with model_job_lock(workspace), coordinator_lock(workspace):
        registry = ReleaseRegistry(workspace / "control.sqlite")
        if fence is not None:
            registry.check_fence(fence)  # fail fast; apply re-checks in its transaction
        binding = canonical_digest({"model_id": model_id, "action": "rollback"})
        cached = registry.receipt(operation_id, binding)
        if cached:
            return cached
        current = registry.active(model_id)
        if current is None or current.predecessor_id is None:
            raise ValueError("active model has no predecessor to restore")
        previous = registry.authorized_release(model_id, current.predecessor_id)
        change = _permission(registry, previous.model, operation_id, None, reviewer)
        ArtifactStore(workspace / "artifacts").verify(previous.artifact_sha256)
        # Loadability is checked before changing the active reference.
        ArtifactStore(workspace / "artifacts").load_object_trusted(previous.artifact_sha256)
        after = ActiveModel(
            model_id=model_id,
            generation=current.generation + 1,
            release_id=previous.release_id,
            predecessor_id=current.release_id,
        )
        receipt = ReleaseReceipt(
            operation_id=operation_id,
            action="rollback",
            decision=None,
            active=after,
            activated=True,
            candidate=None,
            reference_evaluation=None,
        )
        return registry._commit(
            receipt,
            binding,
            current,
            fence=fence,
            runtime=runtime_digest,
            change=change,
            reviewer=reviewer,
        )
