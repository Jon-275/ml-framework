"""Origin-aware forecasting evidence; never flatten rolling fits to one cutoff."""

from __future__ import annotations

import math
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, Field, model_validator

from .base import Contract, Digest, Identifier, NonEmpty, PositiveInt


class SeriesForecastMetric(Contract):
    series_id: NonEmpty
    rows: PositiveInt
    scale: Annotated[float, Field(gt=0)]
    mase: Annotated[float, Field(ge=0)]


class ForecastFold(Contract):
    cutoff: AwareDatetime
    trained_through: AwareDatetime | None = None
    evaluation_start: AwareDatetime
    evaluation_end: AwareDatetime
    panel_digest: Digest
    training_rows: PositiveInt
    series: Annotated[tuple[SeriesForecastMetric, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def coherent_fold(self) -> Self:
        if not self.cutoff < self.evaluation_start <= self.evaluation_end:
            raise ValueError("forecast targets must follow their training origin")
        if self.trained_through is not None and self.trained_through > self.cutoff:
            raise ValueError("fitted history cannot follow forecast issue origin")
        if len({item.series_id for item in self.series}) != len(self.series):
            raise ValueError("duplicate series metric")
        return self


class ForecastEvaluationRecord(Contract):
    kind: Literal["forecast-evaluation"] = "forecast-evaluation"
    model_id: Identifier
    run_id: Identifier
    task: Literal["forecasting"] = "forecasting"
    artifact_sha256: Digest
    policy_digest: Digest
    panel_digest: Digest
    metric: Literal["mase"] = "mase"
    score: Annotated[float, Field(ge=0)]
    expected_rows: PositiveInt
    predicted_rows: PositiveInt
    data_checks: Literal["passed", "failed"]
    artifact_checks: Literal["passed", "failed"]
    folds: Annotated[tuple[ForecastFold, ...], Field(min_length=2)]
    excluded_zero_scale_series: tuple[NonEmpty, ...] = ()
    evaluated_at: AwareDatetime

    @property
    def evaluation_start(self) -> AwareDatetime:
        return min(fold.evaluation_start for fold in self.folds)

    @property
    def evaluation_end(self) -> AwareDatetime:
        return max(fold.evaluation_end for fold in self.folds)

    @model_validator(mode="after")
    def coherent_panel(self) -> Self:
        cutoffs = [fold.cutoff for fold in self.folds]
        if cutoffs != sorted(set(cutoffs)):
            raise ValueError("forecast origins must be unique and increasing")
        cohort = {item.series_id for item in self.folds[0].series}
        if any({item.series_id for item in fold.series} != cohort for fold in self.folds):
            raise ValueError("all origins must evaluate the same series cohort")
        excluded = self.excluded_zero_scale_series
        if len(excluded) != len(set(excluded)) or cohort.intersection(excluded):
            raise ValueError("excluded series must be unique and outside evaluation cohort")
        expected = sum(item.rows for fold in self.folds for item in fold.series)
        if self.expected_rows != expected:
            raise ValueError("forecast row count disagrees with fold evidence")
        averages = []
        for series_id in sorted(cohort):
            entries = [
                item for fold in self.folds for item in fold.series if item.series_id == series_id
            ]
            averages.append(
                sum(item.mase * item.rows for item in entries) / sum(item.rows for item in entries)
            )
        if not math.isclose(
            self.score, sum(averages) / len(averages), rel_tol=1e-10, abs_tol=1e-12
        ):
            raise ValueError("forecast summary must be macro-averaged per-series MASE")
        if self.evaluated_at < self.evaluation_end:
            raise ValueError("forecast evidence predates evaluated observations")
        return self
