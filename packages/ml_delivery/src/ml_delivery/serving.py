"""Pin an active release once per batch and score with unchanged verified artifacts."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

import pandas as pd
from ml_adapters import authority
from ml_adapters.artifacts import ArtifactStore
from ml_adapters.control import SAVED_RUN, coordinator_lock, model_job_lock
from ml_adapters.predictions import PredictionStore
from ml_adapters.registry import ActiveModel, Release, ReleaseRegistry
from ml_adapters.serving_forecasts import ServingForecastStore, serving_digest
from ml_adapters.snapshots import SnapshotStore
from ml_adapters.tabular import TabularStore
from ml_contracts import Contract, ForecastEvaluationRecord, canonical_digest
from ml_contracts.base import Digest, Identifier
from ml_contracts.errors import withheld_error
from ml_framework.algorithm_catalog import require_supported
from ml_framework.algorithms import Classifier
from ml_framework.data import keys, scoring_spec
from ml_framework.forecasting import ForecastArtifact, panel_from_dataset, validate_grid
from ml_framework.frozen_forecast import ForecastGrid, frozen_forecast, serving_grid
from ml_framework.outputs import prediction_digest
from ml_framework.tabular import Regressor, score_regression
from ml_framework.tabular_outputs import tabular_digest
from ml_framework.training import score_binary
from pydantic import AwareDatetime

from .forecast_runner import forecast_runtime_digest
from .runner import RunIdentity, runtime_digest


class ActiveScoreResult(Contract):
    kind: Literal["active-score"] = "active-score"
    run_id: Identifier
    model_id: Identifier
    model_version: str
    snapshot_id: Identifier
    active: ActiveModel
    artifact_sha256: Digest
    runtime_digest: Digest
    prediction_digest: Digest
    prediction_rows: int
    forecast_origin: AwareDatetime | None = None


class ScoreDetail(Contract):
    """Scoring evidence kept separately from the stable public result."""

    version: Literal["1"] = "1"
    issued_at: AwareDatetime
    snapshot_as_of: AwareDatetime
    fit_cutoff: AwareDatetime | None
    excluded: tuple[str, ...]
    output_keys: Digest
    result_digest: Digest


class ScoreReceipt(Contract):
    """Historical batches may have no independently recorded scoring detail."""

    kind: Literal["active-score"] = "active-score"
    result: ActiveScoreResult
    detail: ScoreDetail | None
    detail_digest: Digest | None = None


def _forecast_request(
    workspace: Path, release: Release, frame: pd.DataFrame, as_of: datetime, origin: pd.Timestamp
) -> ForecastGrid:
    """Check the requested snapshot against both the original source and its evaluation."""
    spec = release.model.forecast
    evidence = release.evaluation
    if spec is None or not isinstance(evidence, ForecastEvaluationRecord):
        raise ValueError("missing forecast release evidence")
    dataset = release.model.dataset
    panel = panel_from_dataset(frame, dataset, spec)
    calendar = validate_grid(panel, spec)
    if calendar[-1] > pd.Timestamp(as_of) or calendar[-1] > origin:
        raise ValueError("forecast history exceeds the snapshot or origin")
    prior, history = SnapshotStore(workspace / "snapshots").load(release.snapshot_id)
    if prior.spec.digest() != dataset.digest():
        raise ValueError("incompatible fitted forecast snapshot")
    return serving_grid(
        evidence, spec, origin, set(panel.unique_id), set(history[spec.series_column]), calendar[-1]
    )


def score_active(
    workspace: Path,
    model_id: str,
    snapshot_id: str,
    run_id: str,
    forecast_origin: datetime | None = None,
) -> ActiveScoreResult:
    """Score a snapshot against the active release pinned for this batch."""
    return score_with_detail(workspace, model_id, snapshot_id, run_id, forecast_origin).result


def score_with_detail(
    workspace: Path,
    model_id: str,
    snapshot_id: str,
    run_id: str,
    forecast_origin: datetime | None = None,
) -> ScoreReceipt:
    """Score or verify a batch with its original evidence, leaving legacy detail unknown."""
    RunIdentity(run_id=run_id, snapshot_id=snapshot_id)
    with model_job_lock(workspace), coordinator_lock(workspace):
        registry = ReleaseRegistry(workspace / "control.sqlite")
        journal = registry.journal
        manifest, frame = SnapshotStore(workspace / "snapshots").load(snapshot_id)
        origin = pd.Timestamp(forecast_origin) if forecast_origin else None
        if origin is not None and origin.tzinfo is None:
            raise ValueError("forecast origin must be timezone-aware")
        input_binding = canonical_digest(
            {
                "model_id": model_id,
                "snapshot": manifest.digest(),
                "origin": origin.isoformat() if origin is not None else None,
                "runtime": runtime_digest(),
            }
        )
        with journal._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            pin = conn.execute(
                "SELECT input_binding,active_json FROM scoring_pins WHERE run_id=?", [run_id]
            ).fetchone()
            current = registry.active(model_id, connection=conn)
            active = ActiveModel.model_validate_json(pin[1]) if pin else current
            if active is None:
                raise ValueError("model has no active release")
            if authority.enrolled(conn, model_id):
                input_binding = canonical_digest([input_binding, active.digest()])
            legacy = bool(pin and pin[0] == input_binding)
            if not legacy:
                input_binding = canonical_digest(["score-v1", input_binding, active.digest()])
            if pin and pin[0] != input_binding:
                raise ValueError("batch ID already pins different scoring inputs")
            release = registry.authorized_release(model_id, active.release_id, conn=conn)
            model = release.model
            require_supported(model.algorithm.algorithm_id)
            task = model.algorithm.task
            supervised = task in ("classification", "regression")
            if manifest.spec.digest() != model.dataset.digest() and not (
                supervised and manifest.spec.digest() == scoring_spec(model.dataset).digest()
            ):
                raise ValueError("scoring snapshot schema does not match active model")
            grid = None
            if task == "forecasting":
                as_of = manifest.reference.as_of
                origin = origin if origin is not None else pd.Timestamp(as_of)
                grid = _forecast_request(workspace, release, frame, as_of, origin)
            active_bytes = pin[1] if pin else active.model_dump_json()
            if not pin:
                if conn.execute("SELECT 1 FROM runs WHERE run_id=?", [run_id]).fetchone():
                    raise ValueError("run ID already binds another job or lost its scoring pin")
                conn.execute(
                    "INSERT INTO scoring_pins VALUES (?,?,?)",
                    [run_id, input_binding, active_bytes],
                )
                if conn.execute(
                    "SELECT input_binding,active_json FROM scoring_pins WHERE run_id=?", [run_id]
                ).fetchmany(2) != [(input_binding, active_bytes)]:
                    raise ValueError("missing or changed scoring pin")
        runtime = forecast_runtime_digest() if task == "forecasting" else runtime_digest()
        binding = canonical_digest(
            {"input": input_binding, "active": active.digest(), "runtime": runtime}
        )
        artifacts = ArtifactStore(workspace / "artifacts")
        artifacts.verify(release.artifact_sha256)
        attempt = journal.begin(run_id, binding)
        store = (
            ServingForecastStore(workspace / "analytics.duckdb")
            if task == "forecasting"
            else PredictionStore(workspace / "analytics.duckdb")
            if task == "classification"
            else TabularStore(workspace / "analytics.duckdb", "regression")
        )

        def digest(rows: pd.DataFrame) -> str:
            return (
                serving_digest(rows)
                if task == "forecasting"
                else prediction_digest(rows)
                if task == "classification"
                else tabular_digest(rows, "regression")
            )

        def verify_keys(output: pd.DataFrame) -> None:
            """Compare the output with the complete input key set before use."""
            if grid is not None:
                grid.verify(output)
            elif supervised and (
                len(frame) != len(output) or set(output.row_key) != set(keys(frame, model.dataset))
            ):
                raise ValueError("scoring output keys differ from requested snapshot")

        def receipt(rows: pd.DataFrame, issued: datetime) -> ScoreReceipt:
            """Reconstruct every result field from the authorized request and verified output."""
            result = ActiveScoreResult(
                run_id=run_id,
                model_id=model.model_id,
                model_version=model.model_version,
                snapshot_id=snapshot_id,
                active=active,
                artifact_sha256=release.artifact_sha256,
                runtime_digest=runtime,
                prediction_digest=digest(rows),
                prediction_rows=len(rows),
                forecast_origin=origin.to_pydatetime()
                if task == "forecasting" and origin is not None
                else None,
            )
            if legacy:
                return ScoreReceipt(result=result, detail=None)
            evidence = release.evaluation
            excluded = (
                evidence.excluded_zero_scale_series
                if isinstance(evidence, ForecastEvaluationRecord)
                else ()
            )
            if grid is None:
                key_digest = canonical_digest(sorted(rows.row_key))
            else:
                key_digest = canonical_digest(
                    {
                        "series": [key for key in sorted(grid.series)],
                        "targets": [t.isoformat() for t in grid.targets],
                        "steps": list(range(1, len(grid.targets) + 1)),
                    }
                )
            detail = ScoreDetail(
                issued_at=issued,
                snapshot_as_of=manifest.reference.as_of,
                fit_cutoff=grid.fit.to_pydatetime() if grid is not None else None,
                excluded=excluded,
                output_keys=key_digest,
                result_digest=result.digest(),
            )
            return ScoreReceipt(result=result, detail=detail, detail_digest=detail.digest())

        if attempt.cached_json is not None:
            with journal._connect() as conn:
                if conn.execute(SAVED_RUN, [run_id]).fetchmany(2) != [
                    (run_id, binding, attempt.attempt, attempt.cached_json)
                ]:
                    raise ValueError("inconsistent completed scoring attempt")
            if legacy:
                cached = ScoreReceipt(
                    result=ActiveScoreResult.model_validate_json(attempt.cached_json), detail=None
                )
            else:
                cached = ScoreReceipt.model_validate_json(attempt.cached_json)
                if cached.detail is None:
                    raise ValueError("missing scoring evidence")
            rows = store.read(model.model_id, model.model_version, run_id)
            verify_keys(rows)
            issued = cached.detail.issued_at if cached.detail else datetime.now(UTC)
            if cached != receipt(rows, issued):
                raise ValueError("active batch output no longer matches evidence")
            return cached
        try:
            loaded = artifacts.load_object_trusted(release.artifact_sha256)
            if task == "forecasting":
                if (
                    not isinstance(loaded, ForecastArtifact)
                    or model.forecast is None
                    or grid is None
                    or loaded.forecast.digest() != model.forecast.digest()
                    or len(loaded.models) != len(loaded.cutoffs)
                ):
                    raise ValueError("active artifact is not a forecast bundle")
                rows, index = frozen_forecast(loaded, grid.origin, model.forecast.horizon)
                if loaded.cutoffs[index] != grid.fit:
                    raise ValueError("forecast fit differs from release evidence")
                rows = rows.sort_values(["unique_id", "ds"]).copy()
                rows["cutoff"] = origin
                rows["horizon_step"] = rows.groupby("unique_id").cumcount() + 1
                rows = rows[["unique_id", "cutoff", "ds", "horizon_step", "prediction"]]
            elif task == "classification":
                rows = score_binary(cast(Classifier, loaded), frame, model)
            elif task == "regression":
                rows = score_regression(cast(Regressor, loaded), frame, model)
            else:
                raise ValueError("clustering has no active accuracy-selected release")
            verify_keys(rows)
            output_digest = store.write(model.model_id, model.model_version, run_id, rows)
            stored = store.read(model.model_id, model.model_version, run_id)
            verify_keys(stored)
            saved = receipt(stored, datetime.now(UTC))
            if saved.result.prediction_digest != output_digest:
                raise ValueError("written score digest differs from verified output")
            payload = saved.result.model_dump_json() if legacy else saved.model_dump_json()
        except BaseException as error:
            journal.fail(run_id, attempt.attempt, withheld_error(error))
            raise
        journal.finish(
            run_id, attempt.attempt, payload, scoring=(binding, input_binding, active_bytes)
        )
        return saved
