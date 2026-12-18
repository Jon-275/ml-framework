"""The scores and the paired-bootstrap gain behind a promotion decision (decision D3).

Both models are scored on the same panel, so the gain is estimated by a paired
bootstrap. Each draw samples entities, independent rows or forecast series
with replacement and recomputes the gain. The one-sided
``1 - alpha`` lower bound is the ``alpha`` quantile of the resampled gains.
The random seed is derived from the evidence being compared, so the same
comparison always reaches the same decision.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from ml_contracts import GainEstimate, PromotionPolicy, canonical_digest
from ml_contracts.promotion import DEFAULT_ALPHA, DEFAULT_BOOTSTRAP_RESAMPLES, Metric
from numpy.typing import NDArray
from pydantic import JsonValue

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
