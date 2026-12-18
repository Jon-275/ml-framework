"""Pin an active release once per batch and score with unchanged verified artifacts."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal, cast

import pandas as pd
from ml_adapters.artifacts import ArtifactStore
from ml_adapters.control import coordinator_lock, model_job_lock
from ml_adapters.predictions import PredictionStore
from ml_adapters.registry import ActiveModel, ReleaseRegistry
from ml_adapters.serving_forecasts import ServingForecastStore, serving_digest
from ml_adapters.snapshots import SnapshotStore
from ml_adapters.tabular import TabularStore
from ml_contracts import Contract, canonical_digest
from ml_contracts.base import Digest, Identifier
from ml_contracts.errors import withheld_error
from ml_framework.algorithms import Classifier
from ml_framework.forecasting import ForecastArtifact
from ml_framework.frozen_forecast import frozen_forecast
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


def score_active(
    workspace: Path,
    model_id: str,
    snapshot_id: str,
    run_id: str,
    forecast_origin: datetime | None = None,
) -> ActiveScoreResult:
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
            if pin:
                if pin[0] != input_binding:
                    raise ValueError("batch ID already pins different scoring inputs")
                active = ActiveModel.model_validate_json(pin[1])
            else:
                current = conn.execute(
                    (
                        "SELECT generation,release_id,predecessor_id FROM active_models WHERE model_id=?"  # noqa: E501
                    ),
                    [model_id],
                ).fetchone()
                if current is None:
                    raise ValueError("model has no active release")
                active = ActiveModel(
                    model_id=model_id,
                    generation=current[0],
                    release_id=current[1],
                    predecessor_id=current[2],
                )
            release = registry.authorized_release(model_id, active.release_id, conn=conn)
            if not pin:
                conn.execute(
                    "INSERT INTO scoring_pins VALUES (?,?,?)",
                    [run_id, input_binding, active.model_dump_json()],
                )
        model = release.model
        if model.dataset.digest() != manifest.spec.digest():
            raise ValueError("scoring snapshot schema does not match active model")
        task = model.algorithm.task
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

        if attempt.cached_json:
            cached = ActiveScoreResult.model_validate_json(attempt.cached_json)
            rows = store.read(model.model_id, model.model_version, run_id)
            if len(rows) != cached.prediction_rows or digest(rows) != cached.prediction_digest:
                raise ValueError("active batch output no longer matches evidence")
            return cached
        try:
            loaded = artifacts.load_object_trusted(release.artifact_sha256)
            if task == "forecasting":
                if not isinstance(loaded, ForecastArtifact) or model.forecast is None:
                    raise ValueError("active artifact is not a forecast bundle")
                origin = origin if origin is not None else pd.Timestamp(manifest.reference.as_of)
                rows, _ = frozen_forecast(loaded, origin, model.forecast.horizon)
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
            output_digest = store.write(model.model_id, model.model_version, run_id, rows)
            result = ActiveScoreResult(
                run_id=run_id,
                model_id=model.model_id,
                model_version=model.model_version,
                snapshot_id=snapshot_id,
                active=active,
                artifact_sha256=release.artifact_sha256,
                runtime_digest=runtime,
                prediction_digest=output_digest,
                prediction_rows=len(rows),
                forecast_origin=origin.to_pydatetime()
                if task == "forecasting" and origin is not None
                else None,
            )
            journal.finish(run_id, attempt.attempt, result.model_dump_json())
            return result
        except BaseException as error:
            journal.fail(run_id, attempt.attempt, withheld_error(error))
            raise
