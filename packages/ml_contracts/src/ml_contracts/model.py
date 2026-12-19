"""Task-aware configuration, without importing estimators or data drivers."""

from __future__ import annotations

import re
from typing import Annotated, Literal, Self

from pydantic import Field, JsonValue, model_validator

from .base import ColumnName, Contract, Identifier, NonEmpty, PositiveInt, Task, distinct
from .data import DatasetSpec


class AlgorithmSpec(Contract):
    algorithm_id: Identifier
    implementation_version: NonEmpty
    task: Task
    capabilities: tuple[Literal["predict", "predict_proba", "forecast", "cluster"], ...]
    parameters: dict[str, JsonValue] = Field(default_factory=dict)

    def fit_copy(self) -> Self:
        """Give one builder its own mutable parameter tree, including nested JSON."""
        return self.model_copy(deep=True)

    @model_validator(mode="after")
    def task_capabilities(self) -> Self:
        distinct(self.capabilities, "capabilities")
        required = {
            "classification": "predict",
            "regression": "predict",
            "clustering": "cluster",
            "forecasting": "forecast",
        }[self.task]
        if required not in self.capabilities:
            raise ValueError(f"{self.task} requires capability {required}")
        if "predict_proba" in self.capabilities and self.task != "classification":
            raise ValueError("predict_proba requires classification")
        if "forecast" in self.capabilities and self.task != "forecasting":
            raise ValueError("forecast capability requires forecasting")
        if "cluster" in self.capabilities and self.task != "clustering":
            raise ValueError("cluster capability requires clustering")
        return self


class ForecastSpec(Contract):
    kind: Literal["forecast"] = "forecast"
    series_column: ColumnName
    time_column: ColumnName
    target: ColumnName
    frequency: Literal["hourly", "daily", "weekly", "monthly"]
    horizon: PositiveInt
    seasonal_periods: tuple[Annotated[int, Field(ge=2)], ...] = ()
    future_features: tuple[ColumnName, ...] = ()
    backtest_windows: Annotated[int, Field(ge=2)] = 3

    @model_validator(mode="after")
    def distinct_fields(self) -> Self:
        distinct((self.series_column, self.time_column, self.target), "forecast roles")
        distinct(self.future_features, "future features")
        if len(set(self.seasonal_periods)) != len(self.seasonal_periods):
            raise ValueError("seasonal periods must be unique")
        return self


class ModelContract(Contract):
    kind: Literal["model"] = "model"
    model_id: Identifier
    model_version: NonEmpty
    lifecycle: Literal["draft", "development", "active", "paused"] = "draft"
    intended_use: NonEmpty
    prohibited_uses: Annotated[tuple[NonEmpty, ...], Field(min_length=1)]
    dataset: DatasetSpec
    algorithm: AlgorithmSpec
    forecast: ForecastSpec | None = None
    promotion_policy_ref: Identifier | None = None
    baseline_artifact_ref: NonEmpty | None = None

    @model_validator(mode="after")
    def task_bindings(self) -> Self:
        task = self.algorithm.task
        columns = {column.name: column for column in self.dataset.columns}
        if task in ("regression", "forecasting") and self.dataset.target is not None:
            if columns[self.dataset.target].dtype not in ("integer", "float"):
                raise ValueError("regression and forecasting require a numeric target")
        if task != "clustering" and self.dataset.target is None:
            raise ValueError("supervised and forecasting tasks require a target")
        if task == "forecasting":
            if self.forecast is None:
                raise ValueError("forecasting requires ForecastSpec")
            forecast = self.forecast
            if self.dataset.split.strategy != "temporal":
                raise ValueError("forecasting requires a temporal split")
            if (forecast.time_column, forecast.target) != (
                self.dataset.time_column,
                self.dataset.target,
            ):
                raise ValueError("forecast time and target must match dataset")
            if forecast.series_column not in self.dataset.entity_columns:
                raise ValueError("forecast series must be a dataset entity column")
            if not {forecast.series_column, forecast.time_column} <= set(self.dataset.primary_key):
                raise ValueError("forecast primary key must include series and timestamp")
            columns = {column.name: column for column in self.dataset.columns}
            for name in forecast.future_features:
                if (
                    name not in self.dataset.features
                    or columns[name].availability != "known_future"
                ):
                    raise ValueError("future features must be declared known_future inputs")
        elif self.forecast is not None:
            raise ValueError("ForecastSpec is only applicable to forecasting")
        if self.lifecycle in ("development", "active"):
            if self.baseline_artifact_ref is None:
                raise ValueError("development/active models require a frozen baseline reference")
            if task != "clustering" and self.promotion_policy_ref is None:
                raise ValueError("development/active models require a promotion policy reference")
        return self

    def submitted_copy(self) -> ModelContract:
        """Capture a validated runner-owned model at the 1.x JSON boundary.

        Keep preparing the original separately. Bind the returned model and give
        builders a fresh algorithm fit copy so their edits cannot change its digest.
        """
        return ModelContract.model_validate_json(self.model_dump_json())

    def activation_gaps(self) -> tuple[str, ...]:
        """Structural prerequisites only; no evaluation or runtime activation is performed."""
        gaps: list[str] = []
        if self.lifecycle in ("draft", "paused"):
            gaps.append("lifecycle does not permit activation")
        if self.baseline_artifact_ref is None:
            gaps.append("frozen baseline missing")
        elif not re.fullmatch(r"sha256:[0-9a-f]{64}", self.baseline_artifact_ref):
            gaps.append("frozen baseline requires a sha256 digest")
        if self.promotion_policy_ref is None:
            gaps.append("promotion policy missing")
        if self.algorithm.task == "clustering":
            gaps.append("clustering automatic selection requires a separate policy implementation")
        return tuple(gaps)

    def activation_baseline(self) -> str:
        """Return the required digest, refusing any incomplete activation contract."""
        gaps = self.activation_gaps()
        if gaps:
            raise ValueError(
                "Activation blocked. " + ". ".join(gaps) + ". Current model unchanged."
            )
        assert self.baseline_artifact_ref is not None
        return self.baseline_artifact_ref.removeprefix("sha256:")
