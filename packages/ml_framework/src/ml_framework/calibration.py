"""Fit one binary classifier and an isotonic map before reading final outcomes."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from ml_contracts import ModelContract, canonical_digest
from ml_contracts.base import Contract, Digest, NonEmpty
from ml_contracts.workflow import Calibration
from numpy.typing import NDArray
from pydantic import ConfigDict, Field, TypeAdapter

from .algorithms import probabilities
from .calibration_map import CalibrationMap
from .data import _partition, keys, normalize, scoring_spec
from .history import Time
from .monitoring import Observation, Outcome, WindowMember, WindowSummary, _align, _check, summarize
from .training import _fit_classifier


class CalibrationPlan(Contract):
    """Freeze observation windows and disclose any previous selection rows."""

    model_config = ConfigDict(hide_input_in_errors=True)
    model_digest: Digest
    members: tuple[WindowMember, ...] = Field(repr=False)
    selection_keys: tuple[NonEmpty, ...] = Field(repr=False)
    fit_at: Time
    calibrated_at: Time


class Stage(Contract):
    """All retained development rows must be usable at this cutoff."""

    cutoff: Time
    used: int
    positives: int


class Support(Contract):
    """Account for rows and scores outside the range used to learn the map."""

    method: Literal["isotonic-clip-v1"] = "isotonic-clip-v1"
    model_digest: Digest
    plan_digest: Digest
    submitted: int
    purged: int
    fit: Stage
    calibration: Stage
    minimum: float
    maximum: float
    final: int
    clipped: int


@dataclass(frozen=True, repr=False)
class _Pair:
    """Bind both predictions to the same private observation."""

    raw: Observation
    adjusted: float


@dataclass(frozen=True)
class Prepared:
    """Private in-memory result containing predictions and no fitted objects."""

    support: Support
    _pairs: tuple[_Pair, ...] = field(repr=False)


class CalibrationReport(Contract):
    """Compare probability estimates for the same final rows at one cutoff."""

    support: Support
    raw: WindowSummary
    calibrated: WindowSummary


@contextmanager
def _stage(message: str) -> Iterator[None]:
    """Keep input values and third-party exceptions out of public errors."""
    try:
        yield
        return
    except Exception:  # noqa: BLE001 - third-party errors may include private rows
        raise ValueError(message) from None


def _development(
    name: str, rows: tuple[WindowMember, ...], outcomes: tuple[Outcome, ...], cutoff: Time
) -> tuple[Stage, NDArray[np.int64]]:
    """Refuse partial labels, late data and single-class development windows."""
    with _stage(f"invalid {name} timing or outcome identity"):
        _check(rows, cutoff)
        labels = TypeAdapter(tuple[Outcome, ...]).validate_python(outcomes, strict=True)
        joined = _align(rows, labels, cutoff)
    if joined.missing or joined.immature:
        raise ValueError(
            f"{name} requires labels (missing {joined.missing}, immature {joined.immature})"
        )
    if set(joined.actual) != {0, 1}:
        raise ValueError(f"{name} requires both classes in {len(rows)} rows")
    y = np.asarray(joined.actual, dtype=np.int64)
    return Stage(cutoff=cutoff, used=len(rows), positives=int(y.sum())), y


def prepare_calibration(
    model: ModelContract,
    features: pd.DataFrame,
    plan: CalibrationPlan,
    *,
    fit_outcomes: tuple[Outcome, ...],
    calibration_outcomes: tuple[Outcome, ...],
) -> Prepared:
    """Fit once on earlier windows and freeze both scores for the final window.

    Supply the complete target-free table and only retained development outcomes.
    The temporal split and label horizon determine membership. Declare any rows
    used to select the model in advance. External use cannot be detected here.
    """
    with _stage("invalid calibration contract or plan"):
        model = ModelContract.model_validate(model)
        plan = CalibrationPlan.model_validate(plan)
    if (
        model.algorithm.task != "classification"
        or model.dataset.split.strategy != "temporal"
        or plan.model_digest != model.digest()
    ):
        raise ValueError("use the planned temporal classifier")
    with _stage("invalid target-free table, split or roster"):
        spec = scoring_spec(model.dataset)
        frame = normalize(features, spec)
        assert spec.time_column is not None
        roster = {row.key: row for row in plan.members}
        times = frame[spec.time_column]
        _check(plan.members, max(row.scored_at for row in plan.members))
        if len(roster) != len(plan.members) or len(frame) != len(roster) or times.isna().any():
            raise ValueError
        for key, instant in zip(keys(frame, spec), times, strict=True):
            if roster[key].scored_at != instant:
                raise ValueError
        split = _partition(frame, spec)
        fit_keys = keys(split.train, spec)
        fit = tuple(roster[k] for k in fit_keys)
        calibration = tuple(roster[k] for k in keys(split.validation, spec))
        final = tuple(roster[k] for k in keys(split.test, spec))

    selection = set(plan.selection_keys)
    if len(selection) != len(plan.selection_keys) or selection.difference(fit_keys):
        raise ValueError("declare unique selection keys from retained fit rows only")
    if plan.fit_at >= min(row.scored_at for row in calibration) or plan.calibrated_at >= min(
        row.scored_at for row in final
    ):
        raise ValueError("each development cutoff must precede the next window")
    training, y = _development("fit", fit, fit_outcomes, plan.fit_at)
    mapping, z = _development("calibration", calibration, calibration_outcomes, plan.calibrated_at)

    columns = list(spec.features)
    with _stage("classifier fit or calibration scoring failed"):
        classifier = _fit_classifier(model, split.train[columns], y)
        scores = probabilities(classifier, split.validation[columns])
    with _stage("isotonic fit failed"):
        from sklearn.isotonic import IsotonicRegression

        curve = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(scores, z)
        # Isotonic regression can merge nearly equal scores at either endpoint.
        low, high = float(curve.X_min_), float(curve.X_max_)
    if low == high:
        raise ValueError("calibration requires distinct scores after fitting")
    with _stage("classifier or isotonic final scoring failed"):
        predictions = probabilities(classifier, split.test[columns])
        adjusted = curve.predict(predictions)
        if not np.isfinite(adjusted).all() or (adjusted < 0).any() or (adjusted > 1).any():
            raise ValueError
        pairs = tuple(
            _Pair(Observation(**row.model_dump(), score=float(p)), float(q))
            for row, p, q in zip(final, predictions, adjusted, strict=True)
        )
    support = Support(
        model_digest=plan.model_digest,
        plan_digest=plan.digest(),
        submitted=len(frame),
        purged=len(frame) - len(fit) - len(calibration) - len(final),
        fit=training,
        calibration=mapping,
        minimum=low,
        maximum=high,
        final=len(final),
        clipped=int(np.count_nonzero((predictions < low) | (predictions > high))),
    )
    return Prepared(support, pairs)


def evaluate_calibration(
    prepared: Prepared, final_outcomes: tuple[Outcome, ...], *, as_of: Time
) -> CalibrationReport:
    """Rejoin final outcomes at a cutoff without refitting either prediction."""
    with _stage("invalid final roster, outcomes or review cutoff"):
        raw = tuple(pair.raw for pair in prepared._pairs)
        calibrated = tuple(
            pair.raw.model_copy(update={"score": pair.adjusted}) for pair in prepared._pairs
        )
        return CalibrationReport(
            support=prepared.support,
            raw=summarize(raw, final_outcomes, as_of=as_of),
            calibrated=summarize(calibrated, final_outcomes, as_of=as_of),
        )


def fit_map(
    scores: dict[str, float], outcomes: dict[str, int], *, training: set[str], plan: Calibration
) -> CalibrationMap:
    """Learn a monotone map from mature, disjoint tail predictions of the fixed base."""
    from sklearn.isotonic import IsotonicRegression

    if (
        not training
        or not scores
        or scores.keys() != outcomes.keys()
        or training.intersection(scores)
        or any(type(v) is not int or v not in (0, 1) for v in outcomes.values())
        or any(not 0 <= p <= 1 for p in scores.values())
        or min(sum(outcomes.values()), len(scores) - sum(outcomes.values()))
        < plan.minimum_per_class
    ):
        raise ValueError("CALIBRATION_INVALID")
    order = sorted(scores)
    curve = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(
        [scores[k] for k in order], [outcomes[k] for k in order]
    )
    return CalibrationMap(
        plan=plan,
        keys_digest=canonical_digest(list(order)),
        support=len(scores),
        positives=sum(outcomes.values()),
        x=tuple(float(p) for p in curve.X_thresholds_),
        y=tuple(float(p) for p in curve.y_thresholds_),
    )
