"""Join trusted validation and batch predictions, then deliver committed alerts locally."""

import json
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path

import pandas as pd
from ml_adapters.monitor_ledger import Receipt, record_window
from ml_contracts.scoring import TabularBatch, batch_counts, read_batch
from ml_contracts.workflow import (
    Calibration,
    Clusters,
    FitModel,
    Monitor,
    Partition,
    SavedModel,
    WorkflowSpec,
)
from ml_framework.data import keys, normalize, row_key, scoring_spec
from ml_framework.monitoring import Signals, WindowPoint, compare_windows
from ml_framework.promotion_evidence import _Panel

from .intake import _inspect_payload
from .workflow_expansion import expand
from .workflow_score import _batch


def inspect_window(spec: WorkflowSpec, source: bytes) -> dict[str, int]:
    """Reject out-of-window observations before the coordinator accepts the request."""
    plan = spec.monitoring
    if spec.mode != "monitor" or not isinstance(plan, Monitor):
        raise ValueError("expected a monitor window")
    if spec.model.task in ("regression", "clustering"):
        features = [field for field in spec.data.fields if field.role == "feature"]
        if spec.data.cutoff > plan.as_of or len(features) != 1 or features[0].dtype != "float":
            raise ValueError("Require one numeric input and a batch available by review.")
    rows = _batch(spec, source)
    if not all(plan.observe_start <= t < plan.observe_end for t in rows[spec.data.time]):
        raise ValueError("batch outside observation window")
    return batch_counts(len(rows))


def monitor(
    spec: WorkflowSpec,
    source: bytes,
    *,
    fit_spec: WorkflowSpec,
    fit_source: bytes,
    fit_panel: bytes,
    score_spec: WorkflowSpec,
    score_panel: bytes,
    model_digest: str,
) -> bytes:
    """Read only pinned inputs and predictions. Never run a model or acquire outcomes."""
    plan = spec.monitoring
    batch = read_batch(score_panel)
    if (
        not isinstance(plan, Monitor)
        or not isinstance(spec.model, SavedModel)
        or not isinstance(fit_spec.model, FitModel)
        or spec.model.task != fit_spec.model.task
        or not isinstance(fit_spec.split, Partition)
        or plan.reference_run != spec.model.artifact_run
        or batch.artifact_run != plan.reference_run
        or batch.model_digest != model_digest
        or batch.config_id != score_spec.digest()
        or batch.source_digest != sha256(source).hexdigest()
        or score_spec.mode != "score"
        or score_spec.data != spec.data
        or score_spec.model != spec.model
        or spec.purpose.population != fit_spec.purpose.population
        or spec.purpose.horizon_hours != fit_spec.purpose.horizon_hours
    ):
        raise ValueError("unmatched monitor reference")
    if isinstance(batch, TabularBatch):
        return monitor_numeric(spec, source, fit_spec, fit_source, fit_panel, batch, model_digest)
    if spec.model.task != "classification":
        raise ValueError("expected numeric batch")
    mapping = expand(fit_spec).mapping
    dataset = mapping.dataset
    if len(dataset.features) != 1 or dataset.feature_specs()[0].dtype not in ("integer", "float"):
        raise ValueError("require one monitored numeric input")
    inspected = _inspect_payload(
        fit_source,
        mapping,
        workflow=fit_spec.split,
        features_only=True,
        calibration=fit_spec.calibration if isinstance(fit_spec.calibration, Calibration) else None,
    )
    if inspected.report["issues"] or not inspected.split:
        raise ValueError("invalid reference")
    approved = _Panel.model_validate_json(fit_panel)
    valid = inspected.split.select(inspected.frame, dataset, "validation")
    reference = {r.key: (r.unit, r.candidate) for r in approved.rows if r.partition == "validation"}
    current = {r.key: (r.unit, r.probability) for r in batch.rows}
    if inspect_window(spec, source) != batch.counts:
        raise ValueError("changed batch counts")
    rows = normalize(_batch(score_spec, source), scoring_spec(dataset))

    def points(
        frame: pd.DataFrame, predictions: dict[str, tuple[str, float]]
    ) -> tuple[WindowPoint, ...]:
        """Require exact keys and entity identity in the frozen feature projection."""
        ordered = keys(frame, dataset)
        if set(ordered) != predictions.keys():
            raise ValueError("changed monitor keys")
        result = []
        for key, unit, at, value in zip(
            ordered,
            frame[spec.data.entity],
            frame[spec.data.time],
            frame[dataset.features[0]],
            strict=True,
        ):
            expected, p = predictions[key]
            if row_key((unit,)) != expected:
                raise ValueError("changed monitor unit")
            origin: datetime = at.to_pydatetime()
            result.append(
                WindowPoint(
                    key=key,
                    unit=expected,
                    at=origin,
                    feature=float(value),
                    prediction=p,
                    mature=origin + timedelta(hours=spec.purpose.horizon_hours),
                )
            )
        return tuple(result)

    result = compare_windows(
        points(valid, reference),
        points(rows, current),
        plan,
        task=spec.model.task,
        model_digest=model_digest,
        population=spec.purpose.population,
        config_id=spec.digest(),
        source_digest=batch.source_digest,
    )
    return result.model_dump_json().encode()


def monitor_numeric(
    spec: WorkflowSpec,
    source: bytes,
    fit_spec: WorkflowSpec,
    fit_source: bytes,
    fit_panel: bytes,
    batch: TabularBatch,
    model_digest: str,
) -> bytes:
    """Join aligned site assignments or cost estimates to exact validation and score keys."""
    from .workflow_tabular import _inputs, verify_panel

    plan = spec.monitoring
    model = fit_spec.model
    if (
        not isinstance(plan, Monitor)
        or not isinstance(model, FitModel)
        or model.task not in ("regression", "clustering")
        or batch.task != model.task
        or spec.data.fields != tuple(f for f in fit_spec.data.fields if f.role != "target")
        or spec.data.key != fit_spec.data.key
        or spec.data.entity != fit_spec.data.entity
        or spec.data.time != fit_spec.data.time
        or spec.data.dataset != fit_spec.data.dataset
        or spec.data.preparation != fit_spec.data.preparation
        or inspect_window(spec, source) != batch.counts
    ):
        raise ValueError("changed numeric batch")
    prior = _inputs(fit_spec, fit_source)
    if len(prior.dataset.features) != 1:
        raise ValueError("require one monitored numeric input")
    verify_panel(fit_spec, fit_source, fit_panel, prior.roster.counts)
    feature = prior.dataset.features[0]
    rows = json.loads(fit_panel)["rows"]
    reference = tuple(
        WindowPoint(
            key=m.key,
            unit=site,
            at=m.observed,
            mature=m.mature,
            feature=float(value),
            prediction=float(row["candidate"]),
        )
        for m, site, value, row in zip(
            prior.kept, prior.sites, prior.frame[feature], rows, strict=True
        )
        if m.stage == "validation"
    )
    frame = _batch(spec, source)
    current = []
    for key, site, at, value, score in zip(
        frame[list(spec.data.key)].itertuples(index=False, name=None),
        frame[spec.data.entity],
        frame[spec.data.time],
        frame[feature],
        batch.rows,
        strict=True,
    ):
        if (
            row_key(key) != score.key
            or site != score.unit
            or at < fit_spec.data.cutoff
            or (
                isinstance(model.parameters, Clusters)
                and score.value >= model.parameters.n_clusters
            )
        ):
            raise ValueError("changed numeric keys, timing or cluster identity")
        current.append(
            WindowPoint(
                key=score.key,
                unit=score.unit,
                at=at,
                mature=at + timedelta(hours=spec.purpose.horizon_hours),
                feature=float(value),
                prediction=float(score.value),
            )
        )
    signals = compare_windows(
        reference,
        tuple(current),
        plan,
        task=model.task,
        model_digest=model_digest,
        population=spec.purpose.population,
        config_id=spec.digest(),
        source_digest=batch.source_digest,
    )
    return signals.model_dump_json().encode()


def commit_window(root: Path, panel: bytes) -> Receipt:
    """Deliver transitions only after an authorized analysis is committed."""
    return record_window(root, Signals.model_validate_json(panel))


def reconcile_window(root: Path, panel: bytes, *, expected_generation: int) -> Receipt:
    """Explicitly supersede an exact window, retaining issued alert receipts."""
    return record_window(
        root, Signals.model_validate_json(panel), expected_generation=expected_generation
    )
