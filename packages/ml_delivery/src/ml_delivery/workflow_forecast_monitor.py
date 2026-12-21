"""Compare earlier forecasts with one verified historical origin without relearning."""

import json
from hashlib import sha256
from math import isclose
from typing import Any

from ml_contracts.scoring import TabularBatch
from ml_contracts.workflow import Monitor, SavedModel, WorkflowSpec
from ml_framework.monitoring import WindowPoint, compare_windows

from .intake import _instant


def observe(
    spec: WorkflowSpec,
    source: bytes,
    fit_panel: bytes,
    score_spec: WorkflowSpec,
    score_panel: bytes,
    model_digest: str,
) -> bytes:
    """Use origin load and forecast demand. Exclude all outcomes from this review."""
    plan = spec.monitoring
    batch = TabularBatch.model_validate_json(score_panel)
    if (
        not isinstance(plan, Monitor)
        or not isinstance(spec.model, SavedModel)
        or not spec.model.artifact_run == plan.reference_run == batch.artifact_run
        or batch.model_digest != model_digest
        or batch.source_digest != sha256(source).hexdigest()
        or score_spec.digest() != batch.config_id
        or batch.task != "forecasting"
        or score_spec.data != spec.data
        or score_spec.model != spec.model
        or score_spec.purpose != spec.purpose
        or score_spec.mode != "score"
    ):
        raise ValueError("forecast pins changed")
    saved = {row.key: (row.unit, row.value) for row in batch.rows}
    reference: list[WindowPoint] = []
    current: list[WindowPoint] = []
    items: list[dict[str, Any]] = json.loads(fit_panel)["rows"]
    for item in items:
        origin = _instant(item["origin"])
        site = item["site"]
        lead = item["lead"]
        key = json.dumps([site, item["origin"], item["target"], lead], separators=(",", ":"))
        value = item["candidate"]
        if origin == spec.data.cutoff:
            expected = saved.pop(key, None)
            if (
                expected is None
                or expected[0] != site
                or not isclose(expected[1], value, rel_tol=1e-12, abs_tol=1e-12)
            ):
                raise ValueError("forecast replay changed")
            value = expected[1]
            window = current
        elif plan.reference_start <= origin < plan.reference_end:
            window = reference
        else:
            continue
        window.append(
            WindowPoint(
                key=key,
                unit=site,
                at=origin,
                mature=_instant(item["target"]),
                feature=item["naive"],
                prediction=float(value),
                lead=lead,
            )
        )
    if saved:
        raise ValueError("missing origin")
    return (
        compare_windows(
            tuple(reference),
            tuple(current),
            plan,
            task="forecasting",
            model_digest=model_digest,
            population=spec.purpose.population,
            config_id=spec.digest(),
            source_digest=batch.source_digest,
        )
        .model_dump_json()
        .encode()
    )
