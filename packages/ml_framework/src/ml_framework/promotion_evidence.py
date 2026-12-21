"""The scores and the paired-bootstrap gain behind a promotion decision (decision D3).

Both models are scored on the same panel, so the gain is estimated by a paired
bootstrap. Each draw samples entities, independent rows or forecast series
with replacement and recomputes the gain. The one-sided
``1 - alpha`` lower bound is the ``alpha`` quantile of the resampled gains.
The random seed is derived from the evidence being compared, so the same
comparison always reaches the same decision.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC
from typing import TYPE_CHECKING, Annotated, Literal, Self

if TYPE_CHECKING:
    from .monitoring import Signals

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
from ml_contracts.analysis import (
    AnalysisRecord,
    Count,
    Decision,
    Dispositions,
    Measure,
    Measures,
    MetricRecord,
    Module,
    Modules,
    Reproduction,
    Support,
    Uncertainty,
    direction_for,
)
from ml_contracts.base import Contract, ContractBase, Digest, NonEmpty, PositiveInt, distinct
from ml_contracts.development import Selection
from ml_contracts.promotion import (
    DEFAULT_ALPHA,
    DEFAULT_BOOTSTRAP_RESAMPLES,
    ForecastDependence,
    Metric,
    decide,
    workflow_seed,
)
from ml_contracts.scoring import ScoredBatch, TabularBatch, read_batch
from ml_contracts.timestamps import EvidenceTime
from ml_contracts.workflow import (
    Calibration,
    Evaluation,
    FitModel,
    Partition,
    SavedModel,
    Search,
    WorkflowSpec,
)
from numpy.typing import NDArray
from pydantic import Field, JsonValue, model_validator

from .calibration_map import CalibrationMap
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
    dependence: ForecastDependence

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
        or (estimate.alpha, estimate.resamples) != _settings(policy)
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


class _Pair(ContractBase):
    """One key, one prediction per method and only the permitted outcome."""

    key: NonEmpty
    unit: NonEmpty
    partition: Literal["train", "calibration", "validation", "audit"]
    raw: float | None = None
    label: float | None
    candidate: float
    baseline: float


class _Counts(ContractBase):
    """All source dispositions for a fully accepted input."""

    train: Count
    calibration: Count = 0
    validation: Count
    audit: Count
    purged: Count


class _Panel(ContractBase):
    """Delivery verifies the saved bytes against the frozen, ordered roster first."""

    counts: _Counts
    rows: tuple[_Pair, ...]
    selection: Selection | None = None
    calibration: CalibrationMap | None = None

    @model_validator(mode="after")
    def check_roster(self) -> Self:
        """Refuse incomplete panels or disclosure of sealed outcomes."""
        if self.calibration:
            tail = sorted(r.key for r in self.rows if r.partition == "calibration")
            raw = tuple(r.raw for r in self.rows if r.raw is not None)
            if (
                self.selection
                or self.calibration.support != len(tail)
                or self.calibration.keys_digest != canonical_digest(list(tail))
                or self.calibration.apply(raw) != tuple(r.candidate for r in self.rows)
            ):
                raise ValueError("CALIBRATION_INVALID")
        elif self.counts.calibration or any(r.raw is not None for r in self.rows):
            raise ValueError("missing calibration map")
        if self.selection is not None:
            self.selection.verify()
        distinct(tuple(row.key for row in self.rows), "prediction keys")
        counts = self.counts
        for part, size in (
            ("train", counts.train),
            ("calibration", counts.calibration),
            ("validation", counts.validation),
            ("audit", counts.audit),
        ):
            if sum(r.partition == part for r in self.rows) != size:
                raise ValueError("unmatched prediction panel")
        if not counts.validation or any(
            (r.label is not None) != (r.partition == "validation")
            or not r.key.strip()
            or not r.unit.strip()
            for r in self.rows
        ):
            raise ValueError("invalid evaluation scope")
        return self


def check_calibrated_panel(payload: bytes) -> None:
    """Verify that every mapped value follows its saved raw probability and knots."""
    if _Panel.model_validate_json(payload).calibration is None:
        raise ValueError("missing map")


def _unique_fields(items: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    """Reject duplicate fields, even for individual keyed predictions."""
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate prediction field")
    return result


@dataclass(frozen=True)
class _Validation:
    """Aligned validation data and integer codes for complete histories."""

    y: FloatArray
    candidate: FloatArray
    baseline: FloatArray
    groups: NDArray[np.int64]
    units: tuple[str, ...]
    support: Support

    def losses(self, values: FloatArray) -> FloatArray:
        """Average absolute losses within each business before averaging businesses."""
        totals = np.bincount(self.groups, weights=row_losses("mae", self.y, values))
        return np.asarray(totals / np.bincount(self.groups), dtype=np.float64)


def _aligned(panel: _Panel, rule: Evaluation) -> _Validation:
    """Use first-seen units in frozen renewal order and sorted businesses for expenses."""
    rows = [r for r in panel.rows if r.partition == "validation"]
    units = tuple(dict.fromkeys(r.unit for r in rows))
    events = None
    if rule.primary == "mae":
        if (rule.weight, rule.uncertainty, rule.baseline) != ("entity", "paired_order", "supplied"):
            raise ValueError("unsupported loss design")
        units = tuple(sorted(units))
    elif rule.primary in ("roc_auc", "brier"):
        if (rule.weight, rule.uncertainty, rule.baseline) != (
            "row",
            "paired_linear_capped",
            "training_prevalence",
        ):
            raise ValueError("unsupported ranking design")
        if any(
            not 0 <= r.candidate <= 1 or not 0 <= r.baseline <= 1 or r.baseline != rows[0].baseline
            for r in panel.rows
        ):
            raise ValueError("expected probabilities and a constant training rate")
        if any(r.label not in (0, 1) for r in rows):
            raise ValueError("expected binary outcomes")
        events = min(len({r.unit for r in rows if r.label == label}) for label in (0, 1))
    else:
        raise ValueError("unsupported comparison")
    mapping = {unit: i for i, unit in enumerate(units)}
    return _Validation(
        np.array([r.label for r in rows], dtype=np.float64),
        np.array([r.candidate for r in rows], dtype=np.float64),
        np.array([r.baseline for r in rows], dtype=np.float64),
        np.array([mapping[r.unit] for r in rows], dtype=np.int64),
        units,
        Support(rows=len(rows), units=len(units), events=events, series=None, groups=1),
    )


def _paired_bound(
    data: _Validation, rule: Evaluation, seed: int, point: float, losses: FloatArray | None
) -> Uncertainty:
    """Draw paired histories once, retaining multiplicities and counting undefined draws."""
    if rule.alpha is None or not rule.bootstrap_resamples:
        raise ValueError("missing inference settings")
    units = len(data.units)
    rng = np.random.Generator(np.random.PCG64(seed))
    requested = rule.bootstrap_resamples
    gains = np.empty(requested, dtype=np.float64)
    if losses is None:
        candidate = _ranking_statistic(rule.primary, data.y, data.candidate)
        baseline = _ranking_statistic(rule.primary, data.y, data.baseline)
    for i in range(requested):
        draw = rng.integers(0, units, size=units)
        if losses is None:
            weights = np.bincount(draw, minlength=units)[data.groups]
            gains[i] = candidate(weights) - baseline(weights)
        elif rule.primary == "brier":
            weights = np.bincount(draw, minlength=units)[data.groups]
            gains[i] = np.average(losses, weights=weights)
        else:
            gains[i] = losses[draw].mean()
    usable = int(np.isfinite(gains).sum())
    lower = None
    if losses is None or rule.primary == "brier":
        method = "Paired percentile, linear, capped at gain"
        if usable == requested:
            lower = min(float(np.quantile(gains, rule.alpha, method="linear")), point)
        else:
            method += ". One-class draws omitted. Bound withheld."
    else:
        if usable != requested:
            raise ValueError("nonfinite loss draw")
        method = "Paired percentile, lower order statistic"
        index = max(0, math.ceil(rule.alpha * requested) - 1)
        lower = float(np.partition(gains, index)[index])
    order = canonical_digest(list(data.units))
    return Uncertainty(
        method=method,
        level=1 - rule.alpha,
        lower=lower,
        upper=None,
        seed=str(seed),
        resample=f"Whole {rule.independent_unit} histories, NumPy {np.__version__} "
        f"PCG64, unit order {order}",
        attempted=requested,
        usable=usable,
        omitted=requested - usable,
    )


def _measurement(
    metric: Measure, data: _Validation, rule: Evaluation, seed: int, source: str
) -> MetricRecord:
    """Use the point estimate for both the saved gain and the inference cap."""
    primary = metric == rule.primary
    ranking = metric in ("roc_auc", "average_precision")
    undefined = ranking and data.support.events == 0
    uncertainty = Uncertainty(
        method="Unavailable" if undefined else "Descriptive only",
        level=None,
        lower=None,
        upper=None,
        seed=None,
        resample="No resampling",
        attempted=0,
        usable=0,
        omitted=0,
    )
    candidate = baseline = gain = None
    if not undefined:
        losses = None
        if ranking:
            candidate = score(metric, data.y, data.candidate)
            baseline = score(metric, data.y, data.baseline)
            gain = candidate - baseline
        elif metric == "brier":
            new = row_losses(metric, data.y, data.candidate)
            prior = row_losses(metric, data.y, data.baseline)
            losses = prior - new
            candidate, baseline = float(new.mean()), float(prior.mean())
            gain = baseline - candidate
        else:
            new = data.losses(data.candidate)
            prior = data.losses(data.baseline)
            losses = prior - new
            candidate = float(new.mean())
            baseline = float(prior.mean())
            gain = baseline - candidate
        if primary and len(data.units) > 1 and (metric != "brier" or data.support.events):
            uncertainty = _paired_bound(data, rule, seed, gain, losses)
    return MetricRecord(
        id=metric,
        scope=f"Validation only, {rule.weight} weighted",
        source=source,
        status="undefined" if undefined else "available",
        reason="Only one class" if undefined else "Paired result",
        unit="unitless" if ranking else "squared probability" if metric == "brier" else "USD",
        direction=direction_for(metric),
        candidate=candidate,
        baseline=baseline,
        gain=gain,
        minimum_gain=rule.minimum_improvement if primary else None,
        support=data.support,
        uncertainty=uncertainty,
    )


def evaluate(panel: bytes, rule: Evaluation, *, model_digest: str, config_id: str) -> Measures:
    """Evaluate verified complete keyed predictions under a frozen workflow/1 rule.

    The configuration binds cutoff, horizon, key columns and outcome vintage. The caller
    must authenticate both methods and their joint roster before supplying bytes here.
    """
    rule = Evaluation.model_validate(rule)
    if rule.direction != direction_for(rule.primary) or rule.secondary not in (
        (),
        ("average_precision",) if rule.primary == "roc_auc" else (),
        ("roc_auc",) if rule.primary == "brier" else (),
    ):
        raise ValueError("unsupported metric settings")
    decoded = json.loads(panel, object_pairs_hook=_unique_fields)
    saved = _Panel.model_validate_json(json.dumps(decoded, allow_nan=False))
    if (rule.primary == "brier") != bool(saved.calibration):
        raise ValueError("calibration scope mismatch")
    data = _aligned(saved, rule)
    digest = canonical_digest(
        {
            "config": config_id,
            "rows": [
                [r.key, r.unit, r.label, r.candidate, r.baseline]
                for r in saved.rows
                if r.partition == "validation"
            ],
        }
    )
    reference = canonical_digest(
        {
            "baseline": rule.baseline,
            "predictions": [[r.key, r.baseline] for r in saved.rows if r.partition == "validation"],
        }
    )
    seed = rule.seed
    if seed == "evidence_digest":
        seed = workflow_seed(digest, rule.digest())
    if seed is None:
        raise ValueError("missing comparison seed")
    metrics = tuple(
        _measurement(m, data, rule, seed, digest) for m in (rule.primary, *rule.secondary)
    )
    return Measures(
        panel_digest=digest,
        rule_digest=rule.digest(),
        candidate_digest=model_digest,
        reference_digest=reference,
        config_id=config_id,
        metrics=metrics,
        train=saved.counts.train + saved.counts.calibration,
        validation=saved.counts.validation,
        audit=saved.counts.audit,
        purged=saved.counts.purged,
    )


def _renewal_modules(
    evidence: Measures, decision: Decision, run_id: str, tuning: Module, calibration: Module
) -> Modules:
    """Name every stage and distinguish an evidence failure from a skipped procedure."""
    primary = evidence.metrics[0]
    return Modules(
        C01=Module(status="available", detail=evidence.config_id),
        C02=Module(status="available", detail="reproduction.input"),
        C03=Module(status="available", detail="data"),
        C04=Module(status="available", detail="data.design"),
        C05=Module(status="available", detail=evidence.candidate_digest),
        C06=Module(
            status="available" if primary.status == "available" else "blocked",
            detail="metrics" if primary.status == "available" else primary.reason,
        ),
        C07=Module(
            status="blocked" if decision.verdict == "blocked" else "available",
            detail=f"decision, policy {evidence.rule_digest}",
        ),
        C08=Module(status="available", detail=run_id),
        C09=tuning,
        C10=calibration,
        C11=Module(status="inapplicable", detail="No explanation requested."),
        C12=Module(status="inapplicable", detail="No monitoring requested."),
    )


def assemble_analysis(
    *,
    run_id: str,
    spec: WorkflowSpec,
    config_id: str,
    source_digest: str,
    runtime_digest: str,
    model_digest: str,
    panel: bytes,
    elapsed_seconds: float,
) -> AnalysisRecord:
    """Build the analysis to stage from the actual verified renewal inputs.

    Delivery publishes this record only under a valid attempt fence. A record alone
    cannot establish the completion of either the run or the presentation.
    """
    spec = WorkflowSpec.model_validate_json(spec.model_dump_json())
    if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
        raise ValueError("invalid elapsed duration")
    if len(runtime_digest) != 64 or any(c not in "0123456789abcdef" for c in runtime_digest):
        raise ValueError("invalid runtime identity")
    if spec.mode == "monitor":
        from .monitoring import Signals

        signals = Signals.model_validate_json(
            json.dumps(json.loads(panel, object_pairs_hook=_unique_fields))
        )
        if (
            signals.plan != spec.monitoring
            or signals.model_digest != model_digest
            or signals.source_digest != source_digest
            or signals.rows != spec.data.expected_rows
            or signals.config_id != config_id
            or spec.digest() != config_id
        ):
            raise ValueError("unmatched monitor receipt")
        return _monitor_report(run_id, spec, signals, runtime_digest, elapsed_seconds)
    if spec.mode == "score":
        batch = read_batch(json.dumps(json.loads(panel, object_pairs_hook=_unique_fields)))
        if (
            not isinstance(spec.model, SavedModel)
            or spec.model.task
            != (batch.task if isinstance(batch, TabularBatch) else "classification")
            or spec.model.artifact_run != batch.artifact_run
            or spec.digest() != config_id
            or batch.config_id != config_id
            or batch.source_digest != source_digest
            or batch.model_digest != model_digest
            or len(batch.rows) != spec.data.expected_rows
        ):
            raise ValueError("unmatched score receipt")
        return _score_coverage(run_id, spec, batch, runtime_digest, elapsed_seconds)
    rule = spec.evaluation
    model = spec.model
    split = spec.split
    if (
        spec.mode != "fit_and_evaluate"
        or not isinstance(model, FitModel)
        or model.task != "classification"
        or not isinstance(rule, Evaluation)
        or not isinstance(split, Partition)
        or spec.explanation.method != "none"
        or spec.monitoring.mode != "none"
        or spec.digest() != config_id
    ):
        raise ValueError("expected the frozen fixed classifier design")
    evidence = evaluate(panel, rule, model_digest=model_digest, config_id=config_id)
    if not evidence.train or not evidence.audit:
        raise ValueError("incomplete split")
    selected = json.loads(panel).get("selection")
    tuning = Module(status="inapplicable", detail="Fixed parameters. No tuning requested.")
    method = "Fixed"
    if isinstance(spec.tuning, Search):
        ledger = Selection.model_validate_json(json.dumps(selected))
        if ledger.plan != spec.tuning:
            raise ValueError("selection plan mismatch")
        method = f"Tuned C={ledger.winner}"
        issues = sum(len(a.warnings) for a in ledger.attempts)
        tuning = Module(
            status="available",
            detail=(
                f"{len(ledger.attempts)} forward fits. Equal-fold mean ROC AUC selected "
                f"C={ledger.winner} with first-declared tie order. {issues} warnings. "
                f"One final refit. Grid v1, seed {ledger.plan.seed}, "
                f"{ledger.elapsed_ns / 1e9} of {ledger.plan.timeout_seconds} seconds. "
                f"Private trial ledger {ledger.digest()}."
            ),
        )
    elif selected is not None:
        raise ValueError("unexpected selection")
    calibration = Module(status="inapplicable", detail="No probability calibration requested.")
    extra = ""
    diagnostics: tuple[str, ...] = ()
    if isinstance(spec.calibration, Calibration):
        calibrated = _Panel.model_validate_json(panel)
        if not calibrated.calibration or calibrated.calibration.plan != spec.calibration:
            raise ValueError("CALIBRATION_INVALID")
        if min(calibrated.counts.train, calibrated.counts.calibration) < spec.output.min_cell:
            extra = " Development stage counts withheld due to limited support."
        else:
            extra = (
                f" Development (train) includes {calibrated.counts.train} base-fit rows and "
                f"{calibrated.counts.calibration} separate calibration rows. "
                "The prior and base estimator use the base-fit rows only."
            )
        diagnostics = _calibration_details(calibrated, evidence.metrics[0], spec.output.min_cell)
        calibration = Module(
            status="available", detail=f"Disjoint isotonic map {calibrated.calibration.digest()}."
        )
    purpose = spec.purpose
    decision = decide(
        evidence,
        rule,
        question=purpose.question,
        owner=purpose.reviewer,
        min_cell=spec.output.min_cell,
    )
    identity = canonical_digest(
        {
            "run": run_id,
            "source": source_digest,
            "runtime": runtime_digest,
            "elapsed": elapsed_seconds,
            "evidence": evidence.digest(),
            "decision": decision.digest(),
        }
    )
    design = (
        f"{purpose.population}. {purpose.outcome}. Horizon {purpose.horizon_hours} hours. "
        f"UTC cutoff {spec.data.cutoff.isoformat()}. Positive class {spec.data.positive}. "
        f"{split.strategy} split with {split.gap_hours} extra hours between windows. "
        f"{method} {model.algorithm} using {model.library} {model.implementation}, "
        f"{model.parameters.model_dump_json()}. Training-only {model.transform}. "
        "The comparator is the positive rate in training. Reserved outcomes remain unused." + extra
    )
    return AnalysisRecord(
        schema_version="analysis.v1",
        analysis_id=identity,
        run_id=run_id,
        task=model.task,
        mode=spec.mode,
        run_status="committed",
        decision=decision,
        data=Dispositions(
            design=design,
            source=spec.data.expected_rows,
            train=evidence.train
            - (spec.calibration.rows if isinstance(spec.calibration, Calibration) else 0),
            calibration=spec.calibration.rows if isinstance(spec.calibration, Calibration) else 0,
            validation=evidence.validation,
            audit=evidence.audit,
            purged=evidence.purged,
            excluded=0,
            rejected=0,
            score=0,
            delivered=evidence.train + evidence.validation + evidence.audit,
        ),
        metrics=evidence.metrics,
        diagnostics=(
            "ROC AUC compares the ordering of positive and negative validation cases. "
            "Event support counts distinct units in the less represented class.",
            f"Resampling assumes independent {rule.independent_unit} histories.",
            f"Reference identity {evidence.reference_digest}.",
            *diagnostics,
        ),
        modules=_renewal_modules(evidence, decision, run_id, tuning, calibration),
        reproduction=Reproduction(
            config=config_id,
            input=source_digest,
            model=model_digest,
            runtime=f"{runtime_digest}. Elapsed through scoring {elapsed_seconds} seconds.",
            inventory=(
                "config.json",
                "source.csv",
                "bundle.bin",
                "predictions.json",
                "analysis.json",
                "inventory.json",
            ),
            usage=f"{purpose.intended_use} No activation. Excluded uses include "
            + ", ".join(purpose.excluded_uses),
        ),
    )


def _calibration_details(panel: _Panel, primary: MetricRecord, floor: int) -> tuple[str, ...]:
    """Compare probabilities on the same validation rows in predeclared tenth-width bands."""
    curve = panel.calibration
    assert curve is not None
    rows = [r for r in panel.rows if r.partition == "validation"]
    y = np.asarray([r.label for r in rows], dtype=float)
    raw = tuple(r.raw for r in rows if r.raw is not None)
    raw_loss = score("brier", y, np.asarray(raw))
    assert primary.candidate is not None
    clipped = curve.clipped(raw)
    count = str(clipped) if not (0 < min(clipped, len(rows) - clipped) < floor) else "withheld"
    details = [
        f"Validation Brier reduction from raw to mapped {raw_loss - primary.candidate}.",
        f"Validation endpoint clips {count}. A loss reduction alone cannot establish reliability.",
    ]
    for name, values, brier in (
        ("Raw", raw, raw_loss),
        ("Mapped", tuple(r.candidate for r in rows), primary.candidate),
        ("Prior", tuple(r.baseline for r in rows), primary.baseline),
    ):
        p = np.asarray(values, dtype=float)
        details.append(
            f"{name} validation Brier {brier}, log loss {score('log_loss', y, p)} nats per row."
        )
        bands = np.minimum((10 * p).astype(int), 9)
        table = []
        for i in sorted(set(bands)):
            mask = bands == i
            n = int(mask.sum())
            events = int(y[mask].sum())
            if n < floor or any(0 < v < floor for v in (events, n - events)):
                table = ["All bands withheld for small cells."]
                break
            table.append(f"Band {i + 1}, n={n}, mean {p[mask].mean()}, observed {events / n}.")
        details.append(f"{name} reliability by tenths from 0 to 1. " + " ".join(table))
    return tuple(details)


def _score_coverage(
    run_id: str, spec: WorkflowSpec, batch: ScoredBatch | TabularBatch, runtime: str, elapsed: float
) -> AnalysisRecord:
    """Report coverage only. A future mature comparison requires separate evidence."""
    n = len(batch.rows)
    none = Module(status="inapplicable", detail="No development work requested for scoring.")
    identity = canonical_digest(
        {"run": run_id, "batch": batch.digest(), "runtime": runtime, "elapsed": elapsed}
    )
    return AnalysisRecord(
        schema_version="analysis.v1",
        analysis_id=identity,
        run_id=run_id,
        task=spec.model.task,
        mode="score",
        run_status="committed",
        decision=Decision(
            question=spec.purpose.question,
            verdict="unavailable",
            summary="Scored all approved observations. Outcome comparison unavailable.",
            owner=spec.purpose.reviewer,
            action="Compare with mature outcomes in a separate review.",
            blockers=(),
            limitations="This batch contains no observed outcomes.",
            criteria="Each approved key must have one private score.",
        ),
        data=Dispositions(
            design=f"Applied the saved {spec.model.task} model from {batch.artifact_run} at "
            f"the UTC cutoff {spec.data.cutoff.isoformat()}.",
            source=n,
            rejected=0,
            excluded=0,
            train=0,
            validation=0,
            audit=0,
            purged=0,
            score=n,
            delivered=n,
        ),
        metrics=(),
        diagnostics=("Coverage only. Individual scores remain private.",),
        modules=Modules(
            C01=Module(status="available", detail=batch.config_id),
            C02=Module(status="available", detail=batch.source_digest),
            C03=none,
            C04=Module(status="available", detail="Reused the saved feature transform."),
            C05=Module(status="available", detail=batch.model_digest),
            C06=Module(status="available", detail="Matched all approved batch keys."),
            C07=Module(status="inapplicable", detail="No outcome evidence."),
            C08=Module(status="available", detail=run_id),
            C09=none,
            C10=Module(status="available", detail="Reused the saved isotonic mapping.")
            if isinstance(batch, ScoredBatch) and batch.calibrated
            else none,
            C11=none,
            C12=none,
        ),
        reproduction=Reproduction(
            config=batch.config_id,
            input=batch.source_digest,
            model=batch.model_digest,
            runtime=f"{runtime}. Elapsed through scoring {elapsed} seconds.",
            inventory=(
                "config.json",
                "source.csv",
                "predictions.json",
                "analysis.json",
                "inventory.json",
            ),
            usage=f"{spec.purpose.intended_use} Excluded uses include "
            + ", ".join(spec.purpose.excluded_uses),
        ),
    )


def _monitor_report(
    run_id: str, spec: WorkflowSpec, signals: Signals, runtime: str, elapsed: float
) -> AnalysisRecord:
    """Expose supported aggregate shifts only, with neither cell counts nor a model verdict."""
    enough = signals.units >= max(spec.output.min_cell, signals.plan.min_units)
    shifts = (
        (
            f"Input total variation {signals.input_shift:.12g}. "
            f"Score total variation {signals.score_shift:.12g}."
        )
        if enough
        else "Insufficient units. Shifts withheld."
    )
    skipped = Module(status="inapplicable", detail="Monitoring reuses frozen predictions.")
    detail = Module(status="available" if enough else "blocked", detail=shifts)
    n = signals.rows
    plan = signals.plan
    return AnalysisRecord(
        schema_version="analysis.v1",
        analysis_id=canonical_digest(
            {"run": run_id, "signals": signals.digest(), "runtime": runtime, "elapsed": elapsed}
        ),
        run_id=run_id,
        task=signals.task,
        mode="monitor",
        run_status="committed",
        decision=Decision(
            question=spec.purpose.question,
            verdict="unavailable",
            summary=shifts,
            owner=spec.purpose.reviewer,
            action="Review local alert receipts and investigate changes.",
            blockers=(),
            limitations="Distribution shifts cannot establish outcome performance.",
            criteria=f"Open above {plan.alert_above} with {plan.min_units} units. "
            f"Recovery requires mature evidence below {plan.recover_below}.",
        ),
        data=Dispositions(
            design=f"Reference {plan.reference_run} from {plan.reference_start.isoformat()} "
            f"until {plan.reference_end.isoformat()}. Current {plan.score_run} from "
            f"{plan.observe_start.isoformat()} until {plan.observe_end.isoformat()}. End excluded.",
            source=n,
            rejected=0,
            excluded=0,
            purged=0,
            train=0,
            validation=0,
            audit=0,
            score=n,
            delivered=0,
        ),
        metrics=(),
        diagnostics=("No current outcome comparison. Bin counts remain private.",),
        modules=Modules(
            C01=Module(status="available", detail=signals.config_id),
            C02=Module(status="available", detail=signals.source_digest),
            C03=skipped,
            C04=skipped,
            C05=Module(status="available", detail=signals.model_digest),
            C06=detail,
            C07=skipped,
            C08=Module(status="available", detail=run_id),
            C09=skipped,
            C10=skipped,
            C11=skipped,
            C12=detail,
        ),
        reproduction=Reproduction(
            config=signals.config_id,
            input=signals.source_digest,
            model=signals.model_digest,
            runtime=f"{runtime}. Elapsed {elapsed} seconds.",
            inventory=(
                "config.json",
                "source.csv",
                "predictions.json",
                "analysis.json",
                "inventory.json",
            ),
            usage=spec.purpose.intended_use
            + ". Excluded uses include "
            + ", ".join(spec.purpose.excluded_uses),
        ),
    )
