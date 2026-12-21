"""In-memory hourly forecast assessment for an authorized workflow coordinator."""

from __future__ import annotations

import io
import json
import math
import re
from dataclasses import dataclass
from hashlib import sha256
from time import monotonic

import joblib
import numpy as np
import pandas as pd
from ml_contracts import AlgorithmSpec, DatasetSpec, ForecastSpec, canonical_digest
from ml_contracts.analysis import (
    AnalysisRecord,
    Decision,
    Dispositions,
    Measure,
    MetricRecord,
    Module,
    Modules,
    Reproduction,
    Support,
    Uncertainty,
)
from ml_contracts.csv_format import parse_csv
from ml_contracts.promotion import workflow_seed
from ml_contracts.workflow import ETS, Evaluation, FitModel, Rolling, WorkflowSpec
from ml_framework.algorithm_catalog import resolve_plan
from ml_framework.forecasting import (
    BacktestPlan,
    BacktestResult,
    ForecastArtifact,
    backtest_windows,
    forecast_window,
    rolling_backtest,
)
from ml_framework.promotion_evidence import _lower_bound
from numpy.typing import NDArray

from .forecast_demo import forecast_algorithm, panel_spec
from .forecast_runner import forecast_plan, series_errors
from .intake import _instant


@dataclass(frozen=True)
class _Design:
    """One inspected grid shared by every lead and every comparator."""

    dataset: DatasetSpec
    forecast: ForecastSpec
    plan: BacktestPlan
    algorithm: AlgorithmSpec
    frame: pd.DataFrame
    counts: dict[str, int]
    excluded: int


def _grid(spec: WorkflowSpec, source: bytes, reserve: int) -> pd.DataFrame:
    """Honor physical mappings and maturity. Keep only keys for the common reserve."""
    data = spec.data
    if not data.mature_at or data.totals or len(data.fields) != 3:
        raise ValueError("expected hourly observations with contemporaneous maturity")
    names = {f.role: f.source for f in data.fields}
    table = parse_csv(source, columns=[*names.values(), data.mature_at])
    if len(table.rows) != data.expected_rows:
        raise ValueError("unexpected forecast row count")
    positions = {name: table.header.index(column) for name, column in names.items()}
    maturity = table.header.index(data.mature_at)
    clocks = [_instant(row[positions["time"]]) for row in table.rows]
    times = sorted(set(clocks))
    if len(times) <= reserve:
        raise ValueError("insufficient history")
    start = times[-reserve]
    values = []
    for row, at in zip(table.rows, clocks, strict=True):
        site = row[positions["entity"]]
        if (
            not site.strip()
            or site != site.strip()
            or at > data.cutoff
            or _instant(row[maturity]) != at
            or at.minute
            or at.second
            or at.microsecond
        ):
            raise ValueError("invalid hourly grid or unavailable history")
        # The legacy calendar validator requires a finite cell for every timestamp.
        # Reserve sentinels never enter a fit, a denominator or a scored row.
        target = 0.0 if at >= start else float(row[positions["target"]])
        if not math.isfinite(target):
            raise ValueError("nonfinite demand")
        values.append((site, at, target, at.hour))
    return pd.DataFrame(values, columns=["series_id", "model_time", "load_kw", "hour"])


def _prepare(spec: WorkflowSpec, source: bytes) -> _Design:
    """Validate history, cohort and every denominator before undertaking a fit."""
    model = spec.model
    if (
        not isinstance(model, FitModel)
        or not isinstance(model.parameters, ETS)
        or spec.tuning.mode != "fixed"
        or spec.calibration.mode != "none"
        or spec.monitoring.mode != "none"
        or spec.explanation.method != "none"
    ):
        raise ValueError("unsupported forecast procedure")
    forecast, plan = forecast_plan(spec)
    descriptor = resolve_plan(model)
    algorithm = AlgorithmSpec(
        algorithm_id=descriptor.algorithm,
        implementation_version=model.implementation,
        task="forecasting",
        capabilities=("forecast",),
        parameters=model.parameters.model_dump(mode="json"),
    )
    dataset = panel_spec(spec.data.dataset)
    frame = _grid(spec, source, plan.audit_steps)
    panel, grid, ends, excluded = backtest_windows(frame, dataset, forecast, plan)
    for end in ends:
        forecast_window(panel, grid, end, forecast, plan)
    size = int(panel.unique_id.nunique())
    train = size * min(ends[0], plan.training_window)
    validation = size * len(ends) * forecast.horizon
    audit = plan.audit_steps * (size + len(excluded))
    omitted = len(frame) - train - validation - audit
    counts = dict(train=train, validation=validation, audit=audit, purged=0)
    if omitted:
        counts["excluded"] = omitted
    return _Design(
        dataset,
        forecast,
        plan,
        algorithm,
        frame,
        counts,
        omitted,
    )


def inspect_design(spec: WorkflowSpec, source: bytes) -> dict[str, int]:
    """Count disjoint targets once, regardless of the number of requested windows."""
    return _prepare(spec, source).counts


def _reload(artifact: ForecastArtifact, rows: pd.DataFrame, column: str) -> bytes:
    """Round-trip only the just-fitted in-memory producer and reconcile its entire roster."""
    stream = io.BytesIO()
    joblib.dump(artifact, stream, compress=3)
    payload = stream.getvalue()
    loaded = joblib.load(io.BytesIO(payload))
    if not isinstance(loaded, ForecastArtifact) or loaded.cutoffs != artifact.cutoffs:
        raise ValueError("changed forecast artifact")
    for cutoff, fitted in zip(loaded.cutoffs, loaded.models, strict=True):
        expected = rows[rows.cutoff == cutoff].sort_values(["unique_id", "ds"])
        actual = fitted.predict(artifact.forecast.horizon).sort_values(["unique_id", "ds"])
        if (
            list(expected.unique_id) != list(actual.unique_id)
            or list(expected.ds) != list(actual.ds)
            or not np.allclose(expected[column], actual.prediction, rtol=1e-12, atol=1e-12)
        ):
            raise ValueError("forecast readback differs")
    return payload


def _iso(value: object) -> str:
    """Refuse a malformed forecast grid before serializing the target and cutoff."""
    if not isinstance(value, pd.Timestamp) or value.tz is None:
        raise ValueError("missing UTC timestamp")
    return value.isoformat()


def _panel(result: BacktestResult, frame: pd.DataFrame) -> bytes:
    """Add the last-known-value reference, per-lead absolute errors and private exclusions."""
    rows = result.rows
    history = frame.rename(
        columns={"series_id": "unique_id", "model_time": "cutoff", "load_kw": "naive"}
    )
    paired = rows.merge(history, on=["unique_id", "cutoff"], how="left", validate="many_to_one")
    if paired.naive.isna().any():
        raise ValueError("missing naive history")
    rows["naive"] = paired.naive.to_numpy()
    data = [
        dict(
            site=r.unique_id,
            origin=_iso(r.cutoff),
            target=_iso(r.ds),
            lead=r.horizon_step,
            actual=r.actual,
            candidate=r.prediction,
            baseline=r.baseline,
            naive=r.naive,
            scale=r.scale,
        )
        for r in rows.itertuples()
    ]
    errors = [
        dict(
            lead=lead,
            **{
                col: float(abs(part[col] - part.actual).mean())
                for col in ("prediction", "baseline", "naive")
            },
        )
        for lead, part in rows.groupby("horizon_step")
    ]
    warnings = [
        message for fitted in result.candidate_artifact.models for message in fitted.fit_warnings
    ]
    return json.dumps(
        dict(
            rows=data,
            lead_errors=errors,
            training_counts=result.training_counts,
            exclusions=result.excluded_zero_scale_series,
            warnings=warnings,
        ),
        sort_keys=True,
        allow_nan=False,
    ).encode()


def _paired_bound(gains: NDArray[np.float64], count: int, alpha: float, seed: int) -> float:
    """Draw complete histories with replacement in the fixed sorted series order."""
    return _lower_bound(len(gains), lambda draws: gains[draws].mean(axis=1), count, alpha, seed)


def _metrics(result: BacktestResult, spec: WorkflowSpec) -> tuple[MetricRecord, ...]:
    """Compare nested windows on the identical paired roster with equal series weights."""
    rule = spec.evaluation
    split = spec.split
    if not isinstance(rule, Evaluation) or not isinstance(split, Rolling) or not rule.alpha:
        raise ValueError("missing forecast policy")
    records = []
    for horizon in reversed(split.horizons):
        rows = result.rows[result.rows.horizon_step <= horizon]
        units = int(rows.unique_id.nunique())
        support = Support(rows=len(rows), units=units, series=units, events=len(rows), groups=None)
        for column, name in (("baseline", "seasonal naive"), ("naive", "naive")):
            requested: tuple[Measure, ...] = ("mase", *rule.secondary)
            for kind in requested:
                primary = column == "baseline" and horizon == split.horizons[-1] and kind == "mase"
                estimate = None
                method = "Descriptive comparison"
                seed = None
                if kind == "mase":
                    scores = series_errors(rows, "prediction")
                    prior = series_errors(rows, column)
                    value, base = float(scores.mean()), float(prior.mean())
                    if primary and units >= 2:
                        seed = workflow_seed(
                            canonical_digest(
                                [result.panel_digest, scores.tolist(), prior.tolist()]
                            ),
                            rule.digest(),
                        )
                        gains = (prior - scores).to_numpy()
                        estimate = min(
                            base - value,
                            _paired_bound(gains, rule.bootstrap_resamples, rule.alpha, seed),
                        )
                        method = "One-sided paired percentile, linear, capped at gain"
                elif kind in ("mae", "bias"):
                    delta = rows[["prediction", column]].sub(rows.actual, axis=0)
                    if kind == "mae":
                        delta = delta.abs()
                    value, base = (float(v) for v in delta.groupby(rows.unique_id).mean().mean())
                else:
                    raise ValueError("unsupported forecast diagnostic")
                count = rule.bootstrap_resamples if estimate is not None else None
                records.append(
                    MetricRecord(
                        id=kind,
                        scope=f"Validation leads 1–{horizon}, equal series versus {name}",
                        source=result.panel_digest,
                        status="available",
                        reason="Paired result" if primary else "Descriptive only",
                        unit="unitless" if kind == "mase" else "kW",
                        direction="target" if kind == "bias" else "minimize",
                        candidate=value,
                        baseline=base,
                        gain=None if kind == "bias" else base - value,
                        minimum_gain=rule.minimum_improvement if primary else None,
                        support=support,
                        uncertainty=Uncertainty(
                            method=method,
                            level=None if count is None else 1 - rule.alpha,
                            lower=estimate,
                            upper=None,
                            seed=str(seed) if seed is not None else None,
                            resample="Whole series sorted by ID, PCG64" if count else "No interval",
                            attempted=count,
                            usable=count,
                            omitted=0 if count else None,
                        ),
                    )
                )
    return tuple(records)


def _decision(spec: WorkflowSpec, metric: MetricRecord) -> Decision:
    """Keep the comparison descriptive until independent series are established."""
    rule = spec.evaluation
    if not isinstance(rule, Evaluation):
        raise ValueError("missing forecast policy")
    support = metric.support
    blockers = ["Independence across the series has not been verified."]
    if (support.units or 0) < rule.min_units:
        blockers.append(f"At least {rule.min_units} independent units are required.")
    if (support.rows or 0) < rule.min_rows:
        blockers.append(f"At least {rule.min_rows} matched rows are required.")
    if (support.events or 0) < rule.min_events:
        blockers.append(f"At least {rule.min_events} scored targets are required.")
    if (support.units or 0) < rule.min_group_units:
        blockers.append(f"The full group requires {rule.min_group_units} independent units.")
    if (support.units or 0) < spec.output.min_cell:
        blockers.append("Support falls below the disclosure minimum.")
    if metric.uncertainty.lower is None:
        blockers.append("A complete one-sided paired bound is required.")
    return Decision(
        question=spec.purpose.question,
        verdict="blocked",
        summary="Hold the decision. The seasonal comparison is descriptive.",
        owner=spec.purpose.reviewer,
        action="Check shared demand drivers and obtain verified independent series.",
        blockers=tuple(blockers),
        limitations="Additional hours do not supply additional independent series.",
        criteria=f"Require a positive MASE gain bound of at least {rule.minimum_improvement}.",
    )


def execute(
    spec: WorkflowSpec, source: bytes, *, run_id: str, config_id: str, runtime_digest: str
) -> tuple[bytes | None, bytes, AnalysisRecord]:
    """Evaluate the frozen grid in memory. The coordinator controls all durable publication."""
    began = monotonic()
    spec = WorkflowSpec.model_validate_json(spec.model_dump_json())
    if spec.digest() != config_id or not re.fullmatch("[a-f0-9]{64}", runtime_digest):
        raise ValueError("invalid forecast execution identity")
    design = _prepare(spec, source)
    result = rolling_backtest(
        design.frame,
        design.dataset,
        design.forecast,
        design.algorithm,
        forecast_algorithm("seasonal-naive"),
        design.plan,
    )
    if (
        len(result.rows) != design.counts["validation"]
        or result.audit_rows_reserved != design.counts["audit"]
    ):
        raise ValueError("forecast membership changed")
    fitted = _reload(result.candidate_artifact, result.rows, "prediction")
    prior = _reload(result.baseline_artifact, result.rows, "baseline")
    bundle = len(fitted).to_bytes(8, "big") + fitted + prior
    model_digest = sha256(bundle).hexdigest()
    panel = _panel(result, design.frame)
    metrics = _metrics(result, spec)
    decision = _decision(spec, metrics[0])
    origin = result.candidate_artifact.cutoffs
    history = design.plan.training_window
    count = len(result.excluded_zero_scale_series)
    warnings = sum(len(m.fit_warnings) for m in result.candidate_artifact.models)
    elapsed = monotonic() - began
    data = Dispositions(
        design=f"{spec.purpose.population}. Hourly UTC origins {origin[0]} through {origin[-1]}. "
        f"Fixed AutoETS {design.algorithm.parameters['model']} "
        f"season {design.forecast.seasonal_periods[0]}. "
        f"Each fit uses up to {history} hours per series. Fit rows {result.training_counts}. "
        f"Reserve the final {design.plan.audit_steps} hours once. Count nested targets once. "
        f"{count} series excluded for zero initial seasonal scale. Older history is excluded.",
        source=len(design.frame),
        train=design.counts["train"],
        validation=len(result.rows),
        audit=result.audit_rows_reserved,
        purged=0,
        excluded=design.excluded,
        rejected=0,
        score=0,
        delivered=len(result.rows),
    )
    source_digest = sha256(source).hexdigest()
    panel_digest = sha256(panel).hexdigest()
    identity = canonical_digest(
        dict(
            run=run_id,
            config=config_id,
            input=source_digest,
            runtime=runtime_digest,
            model=model_digest,
            panel=panel_digest,
            decision=decision.digest(),
            elapsed=elapsed,
        )
    )
    modules = Modules(
        C01=Module(status="available", detail=config_id),
        C02=Module(status="available", detail=source_digest),
        C03=Module(status="available", detail=result.panel_digest),
        C04=Module(status="available", detail="Seasonal scales learned from each training window."),
        C05=Module(status="available", detail=model_digest),
        C06=Module(status="available", detail=panel_digest),
        C07=Module(status="blocked", detail="See decision blockers."),
        C08=Module(status="available", detail=run_id),
        C09=Module(status="inapplicable", detail="Fixed procedure."),
        C10=Module(status="inapplicable", detail="No probability calibration."),
        C11=Module(status="inapplicable", detail="No explanation requested."),
        C12=Module(status="inapplicable", detail="No monitoring requested."),
    )
    return (
        bundle,
        panel,
        AnalysisRecord(
            schema_version="analysis.v1",
            analysis_id=identity,
            run_id=run_id,
            task="forecasting",
            mode="fit_and_evaluate",
            run_status="committed",
            decision=decision,
            data=data,
            metrics=metrics,
            diagnostics=(
                f"Primary leads 1–{design.forecast.horizon} against seasonal naive. "
                "Shorter windows and the naive reference are descriptive.",
                f"{warnings} fit warnings. Per-lead absolute errors and exclusions remain private.",
                "Separate historical demonstrations do not establish a shared untouched reserve.",
            ),
            modules=modules,
            reproduction=Reproduction(
                config=config_id,
                input=source_digest,
                model=model_digest,
                runtime=f"{runtime_digest} · statsforecast "
                f"{design.algorithm.implementation_version} · "
                f"NumPy {np.__version__} · {elapsed} seconds",
                inventory=("analysis.json", "predictions.json", "bundle.bin"),
                usage=spec.purpose.intended_use
                + ". Excluded uses include "
                + ", ".join(spec.purpose.excluded_uses)
                + ". No activation.",
            ),
        ),
    )


def verify_panel(spec: WorkflowSpec, source: bytes, panel: bytes, counts: dict[str, int]) -> None:
    """Rebuild the grid and both comparators without fitting after digest verification."""
    design = _prepare(spec, source)
    frame, grid, ends, excluded = backtest_windows(
        design.frame, design.dataset, design.forecast, design.plan
    )
    saved = json.loads(panel)
    if (
        counts != design.counts
        or not isinstance(saved, dict)
        or set(saved) != {"training_counts", "lead_errors", "rows", "warnings", "exclusions"}
        or saved["exclusions"] != list(excluded)
        or not isinstance(saved["rows"], list)
        or len(saved["rows"]) != counts["validation"]
        or len(saved["lead_errors"]) != design.forecast.horizon
    ):
        raise ValueError("forecast roster changed")
    expected = []
    training = []
    season = design.forecast.seasonal_periods[0]
    for end in ends:
        history, targets, cutoff, scales = forecast_window(
            frame, grid, end, design.forecast, design.plan
        )
        training.append(len(history))
        for site, group in targets.groupby("unique_id", sort=True):
            prior = history[history.unique_id == site].y.to_numpy()[-season:]
            for lead, (at, value) in enumerate(zip(group.ds, group.y, strict=True), 1):
                expected.append(
                    dict(
                        site=site,
                        origin=cutoff.isoformat(),
                        target=at.isoformat(),
                        lead=lead,
                        actual=value,
                        baseline=prior[(lead - 1) % season],
                        naive=prior[-1],
                        scale=scales[str(site)],
                    )
                )
    if saved["training_counts"] != training:
        raise ValueError("forecast history changed")
    for row, wanted in zip(saved["rows"], expected, strict=True):
        if not isinstance(row, dict):
            raise ValueError("invalid forecast row")
        candidate = row.pop("candidate", None)
        if type(candidate) not in (int, float) or not math.isfinite(candidate) or row != wanted:
            raise ValueError("forecast evidence changed")


def _targets(spec: WorkflowSpec, source: bytes) -> set[tuple[str, pd.Timestamp]]:
    """Match a requested hourly target grid at one explicit historical origin."""
    from ml_contracts.workflow import SavedModel

    data = spec.data
    names = {f.role: f.source for f in data.fields}
    if (
        spec.mode != "score"
        or not isinstance(spec.model, SavedModel)
        or spec.model.task != "forecasting"
        or len(data.fields) != 2
        or set(names) != {"entity", "time"}
        or data.key != (data.entity, data.time)
        or data.totals
    ):
        raise ValueError("expected a series and target roster")
    table = parse_csv(source, columns=list(names.values()))
    if len(table.rows) != data.expected_rows:
        raise ValueError("incomplete requested grid")
    pairs = set()
    for row in table.records():
        site = row[names["entity"]]
        target = pd.Timestamp(_instant(row[names["time"]]))
        hours = (target - data.cutoff).total_seconds() / 3600
        if (
            not site.strip()
            or site.strip() != site
            or not hours.is_integer()
            or not 1 <= hours <= spec.purpose.horizon_hours
            or (site, target) in pairs
        ):
            raise ValueError("invalid forecast grid")
        pairs.add((site, target))
    return pairs


def inspect_batch(spec: WorkflowSpec, source: bytes) -> dict[str, int]:
    """Check distinct series and targets before looking up model content."""
    from ml_contracts.scoring import batch_counts

    return batch_counts(len(_targets(spec, source)))


def score(
    spec: WorkflowSpec, source: bytes, *, fit_spec: WorkflowSpec, bundle: bytes, model_digest: str
) -> bytes:
    """Replay the last fitted origin, refusing any request requiring new history."""
    from ml_contracts.scoring import TabularBatch, TabularRow, batch_counts
    from ml_contracts.workflow import SavedModel

    roster = _targets(spec, source)
    size = int.from_bytes(bundle[:8], "big")
    if (
        not isinstance(spec.model, SavedModel)
        or not isinstance(fit_spec.model, FitModel)
        or fit_spec.model.task != "forecasting"
        or fit_spec.purpose != spec.purpose
        or tuple(f for f in fit_spec.data.fields if f.role != "target") != spec.data.fields
        or fit_spec.data.key != spec.data.key
        or sha256(bundle).hexdigest() != model_digest
        or not 0 < size < len(bundle) - 8
    ):
        raise ValueError("incompatible forecast producer")
    fitted = joblib.load(io.BytesIO(bundle[8 : 8 + size]))
    if (
        not isinstance(fitted, ForecastArtifact)
        or not fitted.cutoffs
        or len(fitted.cutoffs) != len(fitted.models)
        or fitted.cutoffs[-1] != spec.data.cutoff
    ):
        raise ValueError("no fitted state at this origin")
    origin = fitted.cutoffs[-1]
    predictions = (
        fitted.models[-1].predict(fitted.forecast.horizon).sort_values(["unique_id", "ds"])
    )
    rows = []
    for site, at, value in zip(
        predictions.unique_id, predictions.ds, predictions.prediction, strict=True
    ):
        if (site, at) not in roster:
            raise ValueError("unexpected forecast target")
        roster.remove((site, at))
        lead = int((at - origin).total_seconds() / 3600)
        key = json.dumps([site, _iso(origin), _iso(at), lead], separators=(",", ":"))
        if not math.isfinite(value):
            raise ValueError("missing prediction")
        rows.append(TabularRow(key=key, unit=site, value=float(value)))
    if roster:
        raise ValueError("roster requires new history")
    return (
        TabularBatch(
            task="forecasting",
            artifact_run=spec.model.artifact_run,
            config_id=spec.digest(),
            source_digest=sha256(source).hexdigest(),
            model_digest=model_digest,
            membership=canonical_digest([[r.key, r.unit] for r in rows]),
            counts=batch_counts(len(rows)),
            rows=tuple(rows),
        )
        .model_dump_json()
        .encode()
    )
