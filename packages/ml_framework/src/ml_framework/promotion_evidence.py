"""The scores and the paired-bootstrap gain behind a promotion decision (decision D3).

Both models are scored on the same panel, so the gain is estimated by a paired
bootstrap. Each draw samples entities, independent rows or forecast series
with replacement and recomputes the gain. The one-sided
``1 - alpha`` lower bound is the ``alpha`` quantile of the resampled gains.
The random seed is derived from the evidence being compared, so the same
comparison always reaches the same decision.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC
from typing import Annotated, Literal, Self

import numpy as np
import pandas as pd
from ml_contracts import (
    ForecastEvaluationRecord,
    GainEstimate,
    PromotionDecision,
    PromotionPolicy,
    assess_candidate,
    canonical_digest,
)
from ml_contracts.base import Contract, Digest, NonEmpty, PositiveInt, distinct
from ml_contracts.promotion import DEFAULT_ALPHA, DEFAULT_BOOTSTRAP_RESAMPLES, Metric
from ml_contracts.timestamps import EvidenceTime
from numpy.typing import NDArray
from pydantic import Field, JsonValue, model_validator

from .data import row_key

FloatArray = NDArray[np.float64]

#: Resamples drawn per batch, which bounds the bootstrap's memory.
_BATCH = 100
#: Probabilities are clipped this far from 0 and 1 before taking logs.
_EPSILON = 1e-15


def _auc(y: FloatArray, scores: FloatArray) -> float:
    """The area under the ROC curve from ranks (ties share their average rank)."""
    from scipy.stats import rankdata

    positives = y == 1
    n_pos = int(positives.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def row_losses(metric: str, y: FloatArray, values: FloatArray) -> FloatArray:
    """Per-row losses of a mean-decomposable metric (lower is better).

    Raises:
        ValueError: ``metric`` is not ``log_loss``, ``brier`` or ``mae``.
    """
    if metric == "log_loss":
        p = np.clip(values, _EPSILON, 1 - _EPSILON)
        return np.asarray(-(y * np.log(p) + (1 - y) * np.log(1 - p)), dtype=np.float64)
    if metric == "brier":
        return np.asarray((values - y) ** 2, dtype=np.float64)
    if metric == "mae":
        return np.asarray(np.abs(y - values), dtype=np.float64)
    raise ValueError(f"{metric} is not a per-row loss")


def score(metric: str, y: FloatArray, values: FloatArray) -> float:
    """``metric`` of predictions ``values`` against outcomes ``y``.

    Raises:
        ValueError: an unknown metric (``mase`` is scored by the forecast runner).
    """
    if metric == "average_precision":
        from sklearn.metrics import average_precision_score

        return float(average_precision_score(y, values))
    if metric == "roc_auc":
        return _auc(y, values)
    return float(row_losses(metric, y, values).mean())


def _seed(material: JsonValue) -> int:
    """A reproducible bootstrap seed from what is being compared."""
    return int(canonical_digest({"bootstrap": material})[:16], 16)


def _lower_bound(
    units: int,
    statistic: Callable[[NDArray[np.int64]], FloatArray],
    resamples: int,
    alpha: float,
    seed: int,
    record_usable: Callable[[int], None] | None = None,
) -> float:
    """The ``alpha`` quantile of ``statistic`` over paired bootstrap resamples of ``units``.

    Resamples where the statistic is undefined (one class drawn only) are
    left out; with none left the bound is undefined and the caller gets
    ``nan`` (see :func:`_estimate`).
    """
    rng = np.random.default_rng(seed)
    draws: list[FloatArray] = []
    left = resamples
    while left > 0:
        size = min(_BATCH, left)
        draws.append(statistic(rng.integers(0, units, size=(size, units))))
        left -= size
    gains = np.concatenate(draws)
    gains = gains[np.isfinite(gains)]
    if record_usable is not None:
        record_usable(int(gains.size))
    if gains.size == 0:
        return float("nan")
    return float(np.quantile(gains, alpha))


def _estimate(
    metric: Metric,
    events: int,
    units: int,
    gain: float,
    lower: float,
    alpha: float,
    resamples: int,
) -> GainEstimate | None:
    """The gain evidence, or ``None`` when the gain or its bound cannot be computed.

    A panel with one class only (or one whose every resample draws one class)
    has no ROC AUC, so neither a gain nor a bound exists. ``None`` makes the
    comparison ``blocked`` with reason ``missing_gain_evidence``: a clear
    decision, never a non-finite number in a contract.
    """
    if not (np.isfinite(gain) and np.isfinite(lower)):
        return None
    return GainEstimate(
        metric=metric,
        events=events,
        units=units,
        gain=gain,
        lower_bound=min(lower, gain),
        alpha=alpha,
        resamples=resamples,
    )


def _settings(policy: PromotionPolicy) -> tuple[float, int]:
    """The policy's ``alpha`` and resample count, with the safe defaults."""
    return (
        policy.alpha if policy.alpha is not None else DEFAULT_ALPHA,
        policy.bootstrap_resamples
        if policy.bootstrap_resamples is not None
        else DEFAULT_BOOTSTRAP_RESAMPLES,
    )


def entity_keys(frame: pd.DataFrame, columns: Sequence[str]) -> tuple[str, ...] | None:
    """Encode complete entity keys in panel order, or assume independent rows if undeclared."""
    if not columns:
        return None
    if not frame.columns.is_unique or not set(columns).issubset(frame.columns):
        raise ValueError("missing or ambiguous entity columns")
    identifiers = frame[list(columns)]
    if identifiers.isna().any().any():
        raise ValueError("null entity key")
    keys = []
    for parts in identifiers.itertuples(index=False, name=None):
        if any(isinstance(value, str) and not value.strip() for value in parts):
            raise ValueError("blank entity key")
        keys.append(row_key(parts))
    return tuple(keys)


def _ranking_statistic(
    metric: str, y: FloatArray, values: FloatArray
) -> Callable[[NDArray[np.int64]], float]:
    """Bin tied scores once, then weight each row by its entity's multiplicity in a draw."""
    _, bins = np.unique(values, return_inverse=True)
    positive = y == 1
    negative = ~positive
    size = int(bins.max()) + 1

    def evaluate(weights: NDArray[np.int64]) -> float:
        """Compute the ranking metric without expanding a long history multiple times."""
        pos = np.bincount(bins[positive], weights=weights[positive], minlength=size)
        neg = np.bincount(bins[negative], weights=weights[negative], minlength=size)
        if not pos.sum() or not neg.sum():
            return float("nan")
        if metric == "roc_auc":
            # Each positive wins against lower negatives and ties half of its own bin.
            return float((pos * (neg.cumsum() - neg / 2)).sum() / (pos.sum() * neg.sum()))
        # At each descending threshold, weight precision by the increment in recall.
        positives = pos[::-1]
        totals = (positives + neg[::-1]).cumsum()
        present = positives > 0
        precision = positives.cumsum()[present] / totals[present]
        return float((precision * positives[present]).sum() / pos.sum())

    return evaluate


def tabular_gain(
    policy: PromotionPolicy,
    y: FloatArray,
    candidate: FloatArray,
    reference: FloatArray,
    seed_material: JsonValue,
    *,
    entities: Sequence[str] | None = None,
    record_usable: Callable[[int], None] | None = None,
) -> GainEstimate | None:
    """Estimate the row-weighted gain by resampling paired observations as whole entities.

    Each class counts distinct entities with that label. Mixed histories can support both
    classes. Regression counts all distinct entities. Omitting entity keys assumes rows
    are independent. Fewer than two units gives no evidence.
    """
    if y.ndim != 1 or candidate.shape != y.shape or reference.shape != y.shape:
        raise ValueError("tabular observations and predictions must align")
    n = len(y)
    if entities is not None:
        if (
            isinstance(entities, str)
            or len(entities) != n
            or any(not isinstance(key, str) or not key.strip() for key in entities)
        ):
            raise ValueError("expected one nonempty entity key per observation")
        # First appearance preserves the existing draws for unique entities.
        positions: dict[str, int] = {}
        groups = np.fromiter(
            (positions.setdefault(key, len(positions)) for key in entities), dtype=np.int64, count=n
        )
        units = len(positions)
    else:
        groups = np.arange(n, dtype=np.int64)
        units = n
    if units < 2:
        return None
    events = units
    if policy.task == "classification":
        if not np.isin(y, (0, 1)).all():
            raise ValueError("expected binary observations")
        events = min(len(np.unique(groups[y == label])) for label in (0, 1))
        if events == 0:
            return None
    alpha, resamples = _settings(policy)
    metric = policy.metric
    statistic: Callable[[NDArray[np.int64]], FloatArray]
    if metric in ("roc_auc", "average_precision"):
        cand = _ranking_statistic(metric, y, candidate)
        ref = _ranking_statistic(metric, y, reference)

        def statistic(index: NDArray[np.int64]) -> FloatArray:
            """Difference between ranking scores with identical entity multiplicities."""
            gains = np.empty(len(index), dtype=np.float64)
            for i, draw in enumerate(index):
                weights = np.bincount(draw, minlength=units)[groups]
                gains[i] = cand(weights) - ref(weights)
            return gains

        gain = score(metric, y, candidate) - score(metric, y, reference)
    else:
        improvement = row_losses(metric, y, reference) - row_losses(metric, y, candidate)
        totals = np.bincount(groups, weights=improvement)
        counts = np.bincount(groups)

        def statistic(index: NDArray[np.int64]) -> FloatArray:
            """Weight each sampled history by its full observation count."""
            return np.asarray(
                totals[index].sum(axis=1) / counts[index].sum(axis=1), dtype=np.float64
            )

        gain = float(improvement.mean())
    if not np.isfinite(gain):
        return None
    lower = _lower_bound(units, statistic, resamples, alpha, _seed(seed_material), record_usable)
    return _estimate(metric, events, units, gain, lower, alpha, resamples)


def forecast_gain(
    policy: PromotionPolicy,
    candidate_errors: FloatArray,
    reference_errors: FloatArray,
    rows: int,
    seed_material: JsonValue,
) -> GainEstimate | None:
    """The forecast's MASE gain over the reference, bootstrapped over series.

    ``candidate_errors`` and ``reference_errors`` are each series' mean scaled
    error (MASE is their mean), in the same series order. Events are the
    scored forecast rows.
    """
    alpha, resamples = _settings(policy)
    if (
        candidate_errors.ndim != 1
        or candidate_errors.shape != reference_errors.shape
        or rows < len(candidate_errors)
    ):
        raise ValueError("forecast evidence must have aligned series and valid row counts")
    if len(candidate_errors) < 2:
        return None
    improvement = np.asarray(reference_errors - candidate_errors, dtype=np.float64)

    def statistic(index: NDArray[np.int64]) -> FloatArray:
        """The mean per-series MASE reduction on each resample."""
        return np.asarray(improvement[index].mean(axis=1), dtype=np.float64)

    gain = float(improvement.mean())
    lower = _lower_bound(len(improvement), statistic, resamples, alpha, _seed(seed_material))
    return _estimate(policy.metric, rows, len(improvement), gain, lower, alpha, resamples)


class ForecastSupportPlan(Contract):
    """Predeclare one MASE comparison, the full roster and the independent series floor.

    Each window gives the cutoff, first target and last target. The roster includes
    zero-scale exclusions. Keep the plan digest separately before scoring.
    """

    policy_digest: Digest
    candidate_sha256: Digest
    reference_sha256: Digest
    series: Annotated[tuple[NonEmpty, ...], Field(min_length=1)]
    windows: Annotated[
        tuple[tuple[EvidenceTime, EvidenceTime, EvidenceTime], ...], Field(min_length=2)
    ]
    horizon: PositiveInt
    min_series: Annotated[int, Field(ge=2)]
    dependence: Literal["independent", "unknown", "common_shock", "cross_series"]

    @model_validator(mode="after")
    def check(self) -> Self:
        """Refuse ambiguous series and invalid or repeated origins."""
        distinct(self.series, "series")
        if any(s.strip() != s or not s for s in self.series):
            raise ValueError("invalid series ID")
        previous = None
        for window in self.windows:
            cutoff, start, end = (v.astimezone(UTC) for v in window)
            if not cutoff < start <= end or (previous is not None and previous >= cutoff):
                raise ValueError("invalid forecast windows")
            previous = cutoff
        return self


@dataclass(frozen=True)
class ForecastReview:
    """Review-only result. The historical bound grants no authority to activate."""

    plan_digest: str
    decision_digest: str
    events: int
    series: int
    excluded_series: int
    minimum: int
    candidate_score: float
    reference_score: float
    gain: float
    legacy_lower_bound: float | None
    legacy_status: str
    legacy_reason: str
    blockers: tuple[str, ...]

    @property
    def status(self) -> Literal["withheld", "recommend", "retain"]:
        """Support can withhold a recommendation but cannot reverse a retention."""
        if self.blockers:
            return "withheld"
        return "recommend" if self.legacy_status == "eligible" else "retain"


def _check_forecast_gain(
    policy: PromotionPolicy,
    candidate: ForecastEvaluationRecord,
    reference: ForecastEvaluationRecord,
    estimate: GainEstimate,
) -> None:
    """Replay the runner's paired draws from equal-length folds in series ID order."""

    def errors(record: ForecastEvaluationRecord) -> FloatArray:
        """Use every fold for every series. All fold row counts have already been checked."""
        return np.asarray(
            [
                [item.mase for item in sorted(fold.series, key=lambda m: m.series_id)]
                for fold in record.folds
            ],
            dtype=np.float64,
        ).mean(axis=0)

    replay = forecast_gain(
        policy,
        errors(candidate),
        errors(reference),
        candidate.expected_rows,
        {
            "panel": candidate.panel_digest,
            "candidate": candidate.artifact_sha256,
            "reference": reference.artifact_sha256,
        },
    )
    # The runner averages individual scaled errors. Stored fold means round separately.
    # Never allow a tolerance to move a bound across a policy threshold.
    if (
        replay is None
        or not math.isclose(replay.gain, estimate.gain, rel_tol=1e-10, abs_tol=1e-12)
        or not math.isclose(replay.lower_bound, estimate.lower_bound, rel_tol=1e-10, abs_tol=1e-12)
        or (
            (replay.lower_bound > 0) != (estimate.lower_bound > 0)
            or (replay.lower_bound >= policy.minimum_improvement)
            != (estimate.lower_bound >= policy.minimum_improvement)
        )
    ):
        raise ValueError("forecast gain differs from paired series")


def review_forecast(
    plan: ForecastSupportPlan,
    policy: PromotionPolicy,
    candidate: ForecastEvaluationRecord,
    reference: ForecastEvaluationRecord,
    decision: PromotionDecision,
    *,
    expected_plan: str,
    expected_decision: str,
) -> ForecastReview:
    """Check a trusted forecast decision against an independently retained support plan.

    Supply the plan digest from before scoring and the decision digest from the
    completed comparison. Reject mismatched evidence. Retain descriptive scores
    on insufficient support. Neither source authenticity nor independence is inferred.
    """
    plan = ForecastSupportPlan.model_validate(plan)
    policy = PromotionPolicy.model_validate(policy)
    candidate = ForecastEvaluationRecord.model_validate(candidate)
    reference = ForecastEvaluationRecord.model_validate(reference)
    decision = PromotionDecision.model_validate(decision)
    if (
        plan.digest() != expected_plan
        or decision.digest() != expected_decision
        or plan.policy_digest != policy.digest()
        or plan.candidate_sha256 != candidate.artifact_sha256
        or plan.reference_sha256 != reference.artifact_sha256
        or policy.schema_version != "0.2.0"
        or policy.mode != "automatic"
    ):
        raise ValueError("forecast plan or decision mismatch")
    estimate = decision.gain
    rebuilt = assess_candidate(
        policy, candidate, reference, decided_at=decision.decided_at, gain=estimate
    )
    if rebuilt != decision or decision.reason in ("incomparable_evidence", "failed_checks"):
        raise ValueError("unmatched forecast evidence")
    excluded = candidate.excluded_zero_scale_series
    included = {item.series_id for item in candidate.folds[0].series}
    if included.union(excluded) != set(plan.series) or len(candidate.folds) != len(plan.windows):
        raise ValueError("forecast roster or origins changed")
    blockers = []
    previous_end = None
    for fold, window in zip(candidate.folds, plan.windows, strict=True):
        times = (fold.cutoff, fold.evaluation_start, fold.evaluation_end)
        if tuple(t.astimezone(UTC) for t in times) != tuple(
            t.astimezone(UTC) for t in window
        ) or any(item.rows != plan.horizon for item in fold.series):
            raise ValueError("forecast window or row count changed")
        if previous_end is not None and fold.evaluation_start.astimezone(UTC) <= previous_end:
            if "overlapping horizons" not in blockers:
                blockers.append("overlapping horizons")
        previous_end = fold.evaluation_end.astimezone(UTC)
    if plan.dependence != "independent":
        blockers.append("unsupported dependence")
    if len(included) < plan.min_series:
        blockers.append("insufficient independent series")
    if estimate is None:
        blockers.append("missing gain evidence")
    elif (
        estimate.units != len(included)
        or estimate.events != candidate.expected_rows
        or estimate.resamples != policy.bootstrap_resamples
        or estimate.alpha != policy.alpha
    ):
        raise ValueError("forecast gain support mismatch")
    elif any(
        not math.isfinite(item.mase * len(included))
        for record in (candidate, reference)
        for fold in record.folds
        for item in fold.series
    ):
        blockers.append("unverified resamples")
    else:
        _check_forecast_gain(policy, candidate, reference, estimate)
    if decision.status == "blocked" and decision.reason != "missing_gain_evidence":
        blockers.append(decision.reason)
    return ForecastReview(
        plan_digest=expected_plan,
        decision_digest=expected_decision,
        events=candidate.expected_rows,
        series=len(included),
        excluded_series=len(excluded),
        minimum=plan.min_series,
        candidate_score=candidate.score,
        reference_score=reference.score,
        gain=estimate.gain if estimate else reference.score - candidate.score,
        legacy_lower_bound=estimate.lower_bound if estimate else None,
        legacy_status=decision.status,
        legacy_reason=decision.reason,
        blockers=tuple(blockers),
    )
