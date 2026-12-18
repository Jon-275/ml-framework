"""Serve unchanged fitted origin models; never disguise a refit as evaluated bytes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .forecast_models import FREQUENCIES
from .forecasting import ForecastArtifact


def frozen_forecast(
    bundle: ForecastArtifact, origin: pd.Timestamp, horizon: int, maximum_lead: int = 672
) -> tuple[pd.DataFrame, int]:
    if origin.tzinfo is None or horizon < 1 or horizon > bundle.forecast.horizon:
        raise ValueError("invalid forecast serving origin or horizon")
    eligible = [i for i, cutoff in enumerate(bundle.cutoffs) if cutoff <= origin]
    if not eligible:
        raise ValueError("incumbent has no fitted model preceding the requested origin")
    index = max(eligible, key=lambda i: bundle.cutoffs[i])
    cutoff = bundle.cutoffs[index]
    grid = pd.date_range(
        cutoff, periods=maximum_lead + 1, freq=FREQUENCIES[bundle.forecast.frequency]
    )
    matches = np.flatnonzero(grid == origin)
    if not len(matches):
        raise ValueError("forecast origin exceeds the bounded fitted-model lead or is off-grid")
    offset = int(matches[0])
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
