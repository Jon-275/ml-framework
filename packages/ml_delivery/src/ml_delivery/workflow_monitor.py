"""Join trusted validation and batch predictions, then deliver committed alerts locally."""

from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path

import pandas as pd
from ml_adapters.monitor_ledger import Receipt, record_window
from ml_contracts.scoring import ScoredBatch, batch_counts
from ml_contracts.workflow import Calibration, Monitor, Partition, SavedModel, WorkflowSpec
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
    batch = ScoredBatch.model_validate_json(score_panel)
    if (
        not isinstance(plan, Monitor)
        or not isinstance(spec.model, SavedModel)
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


def commit_window(root: Path, panel: bytes) -> Receipt:
    """Deliver transitions only after an authorized analysis is committed."""
    return record_window(root, Signals.model_validate_json(panel))


def reconcile_window(root: Path, panel: bytes, *, expected_generation: int) -> Receipt:
    """Explicitly supersede an exact window, retaining issued alert receipts."""
    return record_window(
        root, Signals.model_validate_json(panel), expected_generation=expected_generation
    )
