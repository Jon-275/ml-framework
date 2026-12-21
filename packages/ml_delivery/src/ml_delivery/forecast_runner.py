"""Forecast execution with per-origin artifacts, exact grids and run reconciliation."""

from __future__ import annotations

import importlib.metadata
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from ml_adapters.artifacts import ArtifactStore
from ml_adapters.control import coordinator_lock, model_job_lock
from ml_adapters.forecast_predictions import ForecastStore
from ml_adapters.snapshots import SnapshotStore
from ml_contracts import (
    AlgorithmSpec,
    Contract,
    DatasetSpec,
    DataSnapshotRef,
    ForecastEvaluationRecord,
    ForecastFold,
    ForecastSpec,
    ModelContract,
    PromotionDecision,
    PromotionPolicy,
    SeriesForecastMetric,
    assess_candidate,
    canonical_digest,
)
from ml_contracts.base import Digest, Identifier
from ml_contracts.workflow import Rolling, WorkflowSpec
from ml_framework import algorithm_catalog
from ml_framework.forecast_models import alias_warning, forecaster_id
from ml_framework.forecasting import (
    BacktestPlan,
    BacktestResult,
    ForecastArtifact,
    rolling_backtest,
)

from .execution import Execution
from .promotion_evidence import forecast_gain
from .runner import RunIdentity, _cached_rows_match, _verify_cached_artifacts, runtime_digest


class ForecastRunResult(Contract):
    """The recorded result of one forecast backtest run.

    ``algorithm_id`` is the catalog id of the forecaster that ran, whatever
    spelling the contract carries; ``warnings`` holds notes about the inputs,
    such as a deprecated alias id (library fit warnings stay in
    ``fit_warnings``). Results recorded before those two fields existed load
    with ``algorithm_id=None`` and keep their digest
    (:attr:`~ml_contracts.base.ContractBase.DIGEST_OMITS_WHEN_UNSET`), so
    releases bound to them still verify.
    """

    DIGEST_OMITS_WHEN_UNSET = frozenset({"algorithm_id", "warnings"})

    kind: Literal["forecast-run"] = "forecast-run"
    run_id: Identifier
    model_id: Identifier
    model_version: str
    snapshot: DataSnapshotRef
    snapshot_manifest_digest: Digest
    model_contract_digest: Digest
    runtime_digest: Digest
    prediction_digest: Digest
    prediction_rows: int
    development_rows: int
    audit_rows_reserved: int
    plan: BacktestPlan
    candidate: ForecastEvaluationRecord
    baseline: ForecastEvaluationRecord
    decision: PromotionDecision
    fit_warnings: tuple[str, ...] = ()
    algorithm_id: Identifier | None = None
    warnings: tuple[str, ...] = ()


def _schema_differences(expected: DatasetSpec, found: DatasetSpec) -> list[str]:
    """What differs between the model's dataset schema and a snapshot's, field by field.

    Only schema names and settings are named, never record values.
    """
    want = expected.model_dump(mode="json")
    have = found.model_dump(mode="json")
    differences = []
    for name in want:
        if want[name] == have.get(name):
            continue
        if name == "columns":
            mine = {c["name"]: c for c in want[name]}
            theirs = {c["name"]: c for c in have.get(name, [])}
            missing = sorted(set(mine) - set(theirs))
            extra = sorted(set(theirs) - set(mine))
            changed = sorted(c for c in set(mine) & set(theirs) if mine[c] != theirs[c])
            parts = [
                f"{label} {', '.join(names)}"
                for label, names in (
                    ("missing from the snapshot:", missing),
                    ("not in the model:", extra),
                    ("declared differently:", changed),
                )
                if names
            ]
            differences.append("columns (" + "; ".join(parts or ["order differs"]) + ")")
        elif isinstance(want[name], str | int | float | bool) or want[name] is None:
            differences.append(
                f"{name} ({have.get(name)!r} in the snapshot, {want[name]!r} in the model)"
            )
        else:
            differences.append(name)
    return differences


def forecast_runtime_digest() -> str:
    """The digest of the base runtime plus every installed forecasting library version."""
    names = (
        "statsforecast",
        "mlforecast",
        "utilsforecast",
        "coreforecast",
        "statsmodels",
        "numba",
        "llvmlite",
    )
    try:
        versions = {}
        for name in names:
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                pass
    except Exception as error:
        raise RuntimeError("install the ml-delivery[forecast] extra to run forecasting") from error
    return canonical_digest({"base": runtime_digest(), "forecast": dict(versions)})


def series_errors(rows: pd.DataFrame, column: str) -> pd.Series:
    """Each series' mean scaled absolute error of ``column`` (MASE is their mean), by id."""
    scaled = np.abs(rows.actual - rows[column]) / rows.scale
    errors: pd.Series = scaled.groupby(rows.unique_id).mean().sort_index()
    return errors


def _evidence(
    result: BacktestResult,
    model: ModelContract,
    policy: PromotionPolicy,
    run_id: str,
    artifact: str,
    column: str,
) -> ForecastEvaluationRecord:
    """The per-origin, per-series MASE evidence for ``column`` of a backtest."""
    folds = []
    for index, (cutoff, rows) in enumerate(result.rows.groupby("cutoff", sort=True)):
        assert isinstance(cutoff, pd.Timestamp)
        metrics = []
        for series_id, group in rows.groupby("unique_id", sort=True):
            scale = float(group.scale.iloc[0])
            metrics.append(
                SeriesForecastMetric(
                    series_id=str(series_id),
                    rows=len(group),
                    scale=scale,
                    mase=float(np.mean(np.abs(group.actual - group[column])) / scale),
                )
            )
        # Panel identity is common to candidate and baseline and bound to origin.
        fold_panel = canonical_digest(
            {"panel": result.panel_digest, "cutoff": pd.Timestamp(cutoff).isoformat()}
        )
        folds.append(
            ForecastFold(
                cutoff=pd.Timestamp(cutoff).to_pydatetime(),
                evaluation_start=rows.ds.min().to_pydatetime(),
                evaluation_end=rows.ds.max().to_pydatetime(),
                panel_digest=fold_panel,
                training_rows=result.training_counts[index],
                series=tuple(metrics),
            )
        )
    scaled = np.abs(result.rows.actual - result.rows[column]) / result.rows.scale
    score = float(scaled.groupby(result.rows.unique_id).mean().mean())
    return ForecastEvaluationRecord(
        model_id=model.model_id,
        run_id=run_id,
        artifact_sha256=artifact,
        policy_digest=policy.digest(),
        panel_digest=result.panel_digest,
        score=score,
        expected_rows=len(result.rows),
        predicted_rows=len(result.rows),
        data_checks="passed",
        artifact_checks="passed",
        folds=tuple(folds),
        excluded_zero_scale_series=result.excluded_zero_scale_series,
        evaluated_at=datetime.now(UTC),
    )


def _verify_fitted_bundle(
    artifacts: ArtifactStore, digest: str, result: BacktestResult, column: str
) -> None:
    """Reload the saved bundle and check it reproduces the backtest's grid and predictions.

    Raises:
        ValueError: the bundle is invalid or its reloaded forecasts differ.
    """
    bundle = artifacts.load_object_trusted(digest)
    if not isinstance(bundle, ForecastArtifact) or len(bundle.models) != len(bundle.cutoffs):
        raise ValueError("invalid fitted forecast bundle")
    for cutoff, model in zip(bundle.cutoffs, bundle.models, strict=True):
        expected = result.rows[result.rows.cutoff == cutoff].sort_values(["unique_id", "ds"])
        observed = model.predict(bundle.forecast.horizon).sort_values(["unique_id", "ds"])
        if list(expected.unique_id) != list(observed.unique_id) or list(expected.ds) != list(
            observed.ds
        ):
            raise ValueError("reloaded forecaster changed output grid")
        if not np.allclose(expected[column], observed.prediction, rtol=1e-12, atol=1e-12):
            raise ValueError("reloaded forecaster changed predictions")


def run_forecast(
    workspace: Path,
    model: ModelContract,
    policy: PromotionPolicy,
    snapshot_id: str,
    run_id: str,
    plan: BacktestPlan,
) -> ForecastRunResult:
    """Backtest ``model`` on ``snapshot_id`` against the seasonal-naive baseline, once.

    The run is recorded under ``run_id`` in the workspace journal; a completed
    run with the same binding is verified and returned as recorded. The result
    names the forecaster's catalog id, and warns when the contract spells it
    with a deprecated alias.

    Raises:
        UnknownForecasterError: the contract names no forecaster this runner
            builds (checked before the workspace is touched).
        SnapshotNotFoundError: there is no snapshot ``snapshot_id``.
        ValueError: the contract, policy or snapshot do not fit together, or
            saved evidence fails verification.
    """
    identity = RunIdentity(run_id=run_id, snapshot_id=snapshot_id)
    model = model.submitted_copy()
    policy = PromotionPolicy.model_validate_json(policy.model_dump_json())
    plan = BacktestPlan.model_validate_json(plan.model_dump_json())
    if model.algorithm.task != "forecasting" or model.forecast is None:
        raise ValueError("forecast runner requires a forecasting model contract")
    algorithm_id = forecaster_id(model.algorithm.algorithm_id)
    alias = alias_warning(model.algorithm.algorithm_id)
    if (
        model.lifecycle == "paused"
        or policy.task != "forecasting"
        or policy.model_id != model.model_id
    ):
        raise ValueError("paused model or incompatible forecasting policy")
    if model.promotion_policy_ref not in (None, policy.policy_id):
        raise ValueError("model and policy references disagree")
    with model_job_lock(workspace), coordinator_lock(workspace):
        manifest, frame = SnapshotStore(workspace / "snapshots").load(identity.snapshot_id)
        if model.dataset.digest() != manifest.spec.digest():
            differences = _schema_differences(model.dataset, manifest.spec)
            raise ValueError(
                f"snapshot {identity.snapshot_id} does not match the model's dataset: "
                + ("; ".join(differences) or "the schemas differ")
            )
        runtime = forecast_runtime_digest()
        artifacts = ArtifactStore(workspace / "artifacts")
        outputs = ForecastStore(workspace / "analytics.duckdb")
        execution = Execution(
            workspace,
            identity,
            {
                "model": model.digest(),
                "snapshot": manifest.digest(),
                "policy": policy.digest(),
                "plan": plan.digest(),
                "runtime": runtime,
                "kind": "forecast",
            },
        )
        attempt = execution.start
        if attempt.cached_json is not None:
            previous = ForecastRunResult.model_validate_json(attempt.cached_json)
            _verify_cached_artifacts(
                artifacts, previous.candidate.artifact_sha256, previous.baseline.artifact_sha256
            )
            rows = outputs.read(previous.model_id, previous.model_version, previous.run_id)
            if not _cached_rows_match(
                outputs, rows, previous.prediction_rows, previous.prediction_digest
            ):
                raise ValueError("cached forecast rows do not match evidence")
            return previous
        with execution:
            baseline = AlgorithmSpec(
                algorithm_id="seasonal-naive",
                implementation_version=algorithm_catalog.library_version("seasonal-naive"),
                task="forecasting",
                capabilities=("forecast",),
            )
            backtest = rolling_backtest(
                frame, model.dataset, model.forecast, model.algorithm, baseline, plan
            )
            candidate_digest = artifacts.save_object(backtest.candidate_artifact)
            baseline_digest = artifacts.save_object(backtest.baseline_artifact)
            _verify_fitted_bundle(artifacts, candidate_digest, backtest, "prediction")
            _verify_fitted_bundle(artifacts, baseline_digest, backtest, "baseline")
            output_digest = outputs.write(
                model.model_id, model.model_version, run_id, backtest.rows
            )
            candidate = _evidence(backtest, model, policy, run_id, candidate_digest, "prediction")
            reference = _evidence(backtest, model, policy, run_id, baseline_digest, "baseline")
            gain = (
                forecast_gain(
                    policy,
                    series_errors(backtest.rows, "prediction").to_numpy(dtype=np.float64),
                    series_errors(backtest.rows, "baseline").to_numpy(dtype=np.float64),
                    len(backtest.rows),
                    {
                        "panel": candidate.panel_digest,
                        "candidate": candidate_digest,
                        "reference": baseline_digest,
                    },
                )
                if policy.schema_version == "0.2.0" and policy.mode == "automatic"
                else None
            )
            decision = assess_candidate(
                policy, candidate, reference, decided_at=datetime.now(UTC), gain=gain
            )
            result = ForecastRunResult(
                run_id=run_id,
                model_id=model.model_id,
                model_version=model.model_version,
                snapshot=manifest.reference,
                snapshot_manifest_digest=manifest.digest(),
                model_contract_digest=model.digest(),
                runtime_digest=runtime,
                prediction_digest=output_digest,
                prediction_rows=len(backtest.rows),
                development_rows=backtest.development_rows,
                audit_rows_reserved=backtest.audit_rows_reserved,
                plan=plan,
                candidate=candidate,
                baseline=reference,
                decision=decision,
                fit_warnings=tuple(
                    f"{cutoff.isoformat()} [{bundle.algorithm.algorithm_id}]: {message}"
                    for bundle in (backtest.candidate_artifact, backtest.baseline_artifact)
                    for cutoff, fitted in zip(bundle.cutoffs, bundle.models, strict=True)
                    for message in fitted.fit_warnings
                ),
                algorithm_id=algorithm_id,
                warnings=() if alias is None else (alias,),
            )
            execution.finish(result)
            return result


def forecast_plan(spec: WorkflowSpec) -> tuple[ForecastSpec, BacktestPlan]:
    """Bind all nested lead windows to the longest forecast and one common reserve."""
    split = spec.split
    if (
        spec.mode != "fit_and_evaluate"
        or spec.model.task != "forecasting"
        or not isinstance(split, Rolling)
        or not spec.data.target
        or split.group_by != spec.data.entity
        or split.stride != split.horizons[-1]
        or spec.data.key != (spec.data.entity, spec.data.time)
    ):
        raise ValueError("use a contiguous rolling forecast grid")
    return (
        ForecastSpec(
            series_column="series_id",
            time_column="model_time",
            target="load_kw",
            frequency=split.frequency,
            horizon=split.horizons[-1],
            seasonal_periods=(split.season,),
            backtest_windows=split.windows,
        ),
        BacktestPlan(audit_steps=split.reserve_steps, training_window=672, step_size=split.stride),
    )
