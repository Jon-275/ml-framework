"""Apply a pinned, privately produced model to a complete outcome-free batch."""

import io
from decimal import Decimal, localcontext
from hashlib import sha256

import pandas as pd
from ml_contracts import canonical_digest
from ml_contracts.csv_format import parse_cell, parse_csv
from ml_contracts.features import FeatureSpec
from ml_contracts.scoring import ScoredBatch, ScoredRow, TabularBatch, TabularRow, batch_counts
from ml_contracts.workflow import FitModel, SavedModel, WorkflowSpec
from ml_framework import Model
from ml_framework.algorithm_catalog import resolve_plan
from ml_framework.data import keys, normalize, row_key, scoring_spec
from ml_framework.model import FittedBundle

from .intake import _instant
from .workflow_expansion import expand


def _batch(spec: WorkflowSpec, source: bytes) -> pd.DataFrame:
    """Check the frozen mapping, every key and each observation's availability cutoff."""
    if spec.mode not in ("score", "monitor") or not isinstance(spec.model, SavedModel):
        raise ValueError("expected a score batch")
    data = spec.data
    if not any(f.role == "feature" for f in data.fields):
        raise ValueError("missing score features")
    fields = {f.source for f in data.fields}
    clocks = {f.available_at for f in data.fields if f.role == "feature"}
    table = parse_csv(source, columns=sorted(fields | clocks))
    if len(table) != data.expected_rows:
        raise ValueError("batch row count mismatch")
    rules = {f.column: FeatureSpec(name=f.column, dtype=f.dtype) for f in data.fields}
    records = []
    seen: set[str] = set()
    totals = {t.column: Decimal(0) for t in data.totals}
    with localcontext() as context:
        context.prec = 700
        for raw in table.records():
            row: dict[str, object] = {}
            for field in data.fields:
                text = raw[field.source]
                value = parse_cell(rules[field.column], text)
                if value is None or (isinstance(value, str) and not value.strip()):
                    raise ValueError("missing batch value")
                if (
                    field.dtype == "integer"
                    and isinstance(value, int)
                    and not -(2**63) <= value < 2**63
                ):
                    raise ValueError("integer outside batch range")
                row[field.column] = _instant(text) if field.dtype == "datetime" else value
                if field.column in totals:
                    totals[field.column] += Decimal(text)
            origin = _instant(raw[next(f.source for f in data.fields if f.role == "time")])
            if origin > data.cutoff or any(_instant(raw[c]) > origin for c in clocks):
                raise ValueError("late score input")
            key = row_key(tuple(row[name] for name in data.key))
            if key in seen:
                raise ValueError("duplicate score key")
            seen.add(key)
            records.append(row)
    if any(totals[t.column] != Decimal(t.expected) for t in data.totals):
        raise ValueError("batch total mismatch")
    return pd.DataFrame(records, dtype=object)


def inspect_batch(spec: WorkflowSpec, source: bytes) -> dict[str, int]:
    """Inspect approved inputs without opening any model or requiring labels."""
    if spec.mode != "score":
        raise ValueError("expected score mode")
    if isinstance(spec.model, SavedModel) and spec.model.task == "forecasting":
        from .workflow_forecast import inspect_batch as inspect_forecast

        return inspect_forecast(spec, source)
    return batch_counts(len(_batch(spec, source)))


def score(
    spec: WorkflowSpec, source: bytes, *, fit_spec: WorkflowSpec, bundle: bytes, model_digest: str
) -> bytes:
    """Score an operator-trusted local bundle after ModelIO pins its successful fit run.

    The coordinator must authorize the named fit and supply its trusted config, bytes
    and independent digest together. A user-provided digest cannot establish trust.
    """
    import joblib

    spec = WorkflowSpec.model_validate_json(spec.model_dump_json())
    fit_spec = WorkflowSpec.model_validate_json(fit_spec.model_dump_json())
    if (
        spec.mode != "score"
        or not isinstance(spec.model, SavedModel)
        or not isinstance(fit_spec.model, FitModel)
        or spec.model.task != fit_spec.model.task
        or len(bundle) <= 64
        or sha256(bundle).hexdigest() != model_digest
    ):
        raise ValueError("unverified model")
    if spec.model.task == "forecasting":
        from .workflow_forecast import score as forecast_score

        return forecast_score(
            spec, source, fit_spec=fit_spec, bundle=bundle, model_digest=model_digest
        )
    original = fit_spec.data
    data = spec.data
    if (
        data.dataset != original.dataset
        or data.preparation != original.preparation
        or data.key != original.key
        or data.time != original.time
        or data.entity != original.entity
        or spec.purpose.horizon_hours != fit_spec.purpose.horizon_hours
        or data.fields != tuple(f for f in original.fields if f.role != "target")
    ):
        raise ValueError("FEATURE_MISMATCH")
    if spec.model.task in ("regression", "clustering"):
        from .workflow_tabular import apply_numeric

        batch_frame = _batch(spec, source)
        if batch_frame[data.time].min() < original.cutoff:
            raise ValueError("batch precedes fit cutoff")
        features = [f.column for f in data.fields if f.role == "feature"]
        values = apply_numeric(fit_spec.model, batch_frame[features], bundle)
        records = tuple(
            TabularRow(key=row_key(key), unit=unit, value=value)
            for key, unit, value in zip(
                batch_frame[list(data.key)].itertuples(index=False, name=None),
                batch_frame[data.entity],
                values,
                strict=True,
            )
        )
        return (
            TabularBatch(
                task=spec.model.task,
                artifact_run=spec.model.artifact_run,
                config_id=spec.digest(),
                source_digest=sha256(source).hexdigest(),
                model_digest=model_digest,
                membership=canonical_digest([[r.key, r.unit] for r in records]),
                counts=batch_counts(len(records)),
                rows=records,
            )
            .model_dump_json()
            .encode()
        )
    dataset = expand(fit_spec).mapping.dataset
    frame = normalize(_batch(spec, source), scoring_spec(dataset))
    if frame[data.time].min() < original.cutoff:
        raise ValueError("batch precedes fit cutoff")
    model = Model(resolve_plan(fit_spec.model))
    fitted = joblib.load(io.BytesIO(bundle[64:]))
    if not isinstance(fitted, FittedBundle):
        raise ValueError("invalid bundle")
    if (fitted.calibration.plan if fitted.calibration else None) != (
        fit_spec.calibration if fit_spec.calibration.mode != "none" else None
    ):
        raise ValueError("changed calibration plan")
    if (fitted.selection.plan if fitted.selection else None) != (
        fit_spec.tuning if fit_spec.tuning.mode != "fixed" else None
    ):
        raise ValueError("changed search plan")
    if fitted.selection:
        fitted.selection.verify()
        if fitted.selection.winner != fitted.candidate.C:
            raise ValueError("changed selected parameter")
    members = list(
        zip(keys(frame, dataset), [row_key((unit,)) for unit in frame[data.entity]], strict=True)
    )
    predictions = model.predict(fitted, frame, dataset)
    if [p.key for p in predictions] != [key for key, _ in members]:
        raise ValueError("unmatched scoring batch")
    result = ScoredBatch(
        artifact_run=spec.model.artifact_run,
        config_id=spec.digest(),
        source_digest=sha256(source).hexdigest(),
        model_digest=model_digest,
        membership=canonical_digest([[k, u] for k, u in members]),
        calibrated=fitted.calibration is not None,
        counts=batch_counts(len(frame)),
        rows=tuple(
            ScoredRow(key=k, unit=u, probability=p.candidate)
            for (k, u), p in zip(members, predictions, strict=True)
        ),
    )
    return result.model_dump_json().encode()
