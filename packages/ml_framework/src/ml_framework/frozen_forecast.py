"""Serve unchanged fitted origin models; never disguise a refit as evaluated bytes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from ml_contracts import ForecastEvaluationRecord, ForecastSpec

from .forecast_models import FREQUENCIES
from .forecasting import ForecastArtifact

MAXIMUM_LEAD = 672


@dataclass(frozen=True)
class ForecastGrid:
    """Expected serving keys derived from release evidence, independent of predictions."""

    series: frozenset[str]
    origin: pd.Timestamp
    targets: tuple[pd.Timestamp, ...]
    fit: pd.Timestamp

    def verify(self, rows: pd.DataFrame) -> None:
        """Require a bijection between stored keys and declared series and steps."""
        ordered = rows.sort_values(["unique_id", "ds"])
        times = list(self.targets)
        if (
            len(ordered) != len(self.series) * len(times)
            or ordered.unique_id.isna().any()
            or set(ordered.unique_id) != self.series
            or list(ordered.ds) != times * len(self.series)
            or list(ordered.horizon_step) != list(range(1, len(times) + 1)) * len(self.series)
            or not (ordered.cutoff == self.origin).all()
            or ordered.cutoff.isna().any()
            or ordered.prediction.isna().any()
            or not np.isfinite(ordered.prediction).all()
            or not (ordered.groupby("unique_id").size() == len(times)).all()
        ):
            raise ValueError("forecast output does not match the requested grid")


def serving_grid(
    evaluation: ForecastEvaluationRecord,
    forecast: ForecastSpec,
    origin: pd.Timestamp,
    requested: set[str],
    fitted: set[str],
    history_end: pd.Timestamp,
) -> ForecastGrid:
    """Reconcile the roster and check the timezone-aware history on the UTC grid."""
    cohort = frozenset(item.series_id for item in evaluation.folds[0].series)
    if requested != fitted or fitted != cohort.union(evaluation.excluded_zero_scale_series):
        raise ValueError(
            "Scoring withheld. The requested population differs from the fitted roster. "
            f"Missing {len(fitted - requested)}, unexpected {len(requested - fitted)}. "
            "Check the fitted and requested snapshot IDs before retrying."
        )
    cutoffs = tuple(pd.Timestamp(f.trained_through or f.cutoff) for f in evaluation.folds)
    index, _ = _selection(cutoffs, origin, forecast, MAXIMUM_LEAD)
    fit = cutoffs[index].tz_convert("UTC")
    if history_end.tzinfo is None:
        raise ValueError("forecast history must be timezone-aware")
    history_end = history_end.tz_convert("UTC")
    # validate_grid has already checked spacing, so compare one instant for phase.
    if forecast.frequency == "monthly":
        aligned = (
            history_end.day == 1 and history_end - history_end.normalize() == fit - fit.normalize()
        )
    else:
        period = pd.tseries.frequencies.to_offset(FREQUENCIES[forecast.frequency])
        aligned = (history_end - fit).value % period.nanos == 0
    if not aligned:
        raise ValueError("forecast history calendar is off the fitted grid")
    targets = pd.date_range(
        origin.tz_convert("UTC"), periods=forecast.horizon + 1, freq=FREQUENCIES[forecast.frequency]
    )[1:]
    return ForecastGrid(cohort, origin, tuple(targets), cutoffs[index])


def _selection(
    cutoffs: tuple[pd.Timestamp, ...],
    origin: pd.Timestamp,
    forecast: ForecastSpec,
    maximum_lead: int,
) -> tuple[int, int]:
    """Resolve the latest eligible fit and the exact lead for a requested origin."""
    eligible = [i for i, cutoff in enumerate(cutoffs) if cutoff <= origin]
    if not eligible:
        raise ValueError("incumbent has no fitted model preceding the requested origin")
    index = max(eligible, key=lambda i: cutoffs[i])
    grid = pd.date_range(
        cutoffs[index], periods=maximum_lead + 1, freq=FREQUENCIES[forecast.frequency]
    )
    matches = np.flatnonzero(grid == origin)
    if not len(matches):
        raise ValueError("forecast origin exceeds the bounded fitted-model lead or is off-grid")
    return index, int(matches[0])


def frozen_forecast(
    bundle: ForecastArtifact, origin: pd.Timestamp, horizon: int, maximum_lead: int = MAXIMUM_LEAD
) -> tuple[pd.DataFrame, int]:
    """Project from unchanged fitted bytes using a bounded calendar lead."""
    if origin.tzinfo is None or horizon < 1 or horizon > bundle.forecast.horizon:
        raise ValueError("invalid forecast serving origin or horizon")
    index, offset = _selection(bundle.cutoffs, origin, bundle.forecast, maximum_lead)
    predictions = bundle.models[index].predict(offset + horizon)
    predictions = predictions[predictions.ds > origin].copy()
    if (
        predictions.empty
        or predictions.duplicated(["unique_id", "ds"]).any()
        or not np.isfinite(predictions.prediction).all()
    ):
        raise ValueError("invalid frozen forecast output")
    if not (predictions.groupby("unique_id").size() == horizon).all():
        raise ValueError("incomplete frozen forecast horizon")
    return predictions, index
