"""Isolated task extensions use the production catalog and factories."""

from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import pytest
from ml_contracts import AlgorithmSpec, ColumnSpec, DatasetSpec, ForecastSpec, SplitSpec
from ml_framework import algorithm_catalog as catalog
from ml_framework.algorithms import make_classifier, probabilities, published_parameters
from ml_framework.forecast_models import make_forecaster


def _reload[T](model: T) -> T:
    """Only reload the synthetic model serialized in this call."""
    stream = BytesIO()
    joblib.dump(model, stream)
    stream.seek(0)
    loaded: T = joblib.load(stream)
    return loaded


def test_ext_model() -> None:
    """Register temporarily and prove both tasks with no permanent catalog edits."""
    from ml_framework.algorithms import GAUSSIAN
    from ml_framework.forecast_models import TRAILING_MEAN

    before = catalog.all_algorithms()
    catalog.register(GAUSSIAN)
    try:
        catalog.register(TRAILING_MEAN)
        try:
            for descriptor in (GAUSSIAN, TRAILING_MEAN):
                with pytest.raises(ValueError):
                    catalog.register(descriptor)
                with pytest.raises(ValueError):
                    catalog.resolve(descriptor.id, "regression")
                assert isinstance(catalog.tuning(descriptor.id), catalog.NotTuned)
                assert len(catalog.artifact_classes(descriptor.id, descriptor.tasks[0])) == 1
            _classifier()
            _forecast()
        finally:
            catalog.unregister(TRAILING_MEAN.id)
    finally:
        catalog.unregister(GAUSSIAN.id)
    assert catalog.all_algorithms() == before


def _classifier() -> None:
    spec = AlgorithmSpec(
        algorithm_id="sklearn.gaussian-nb",
        implementation_version=catalog.library_version("gaussian-nb"),
        capabilities=("predict", "predict_proba"),
        task="classification",
        parameters={"var_smoothing": 1e-5},
    )
    assert published_parameters(spec.algorithm_id, spec.task) == {"var_smoothing": 1e-9}
    dataset = DatasetSpec(
        dataset_id="dense",
        columns=(
            ColumnSpec(name="id", dtype="integer"),
            ColumnSpec(name="x", dtype="float"),
            ColumnSpec(name="y", dtype="integer", availability="after_outcome"),
        ),
        features=("x",),
        primary_key=("id",),
        target="y",
        split=SplitSpec(strategy="random"),
    )
    with pytest.raises(ValueError):
        make_classifier(spec.model_copy(update={"parameters": {"var_smoothing": 0}}), dataset)
    labels = np.array([1, 1, 0, 0])
    frame = pd.DataFrame({"x": [5.0, 4.0, 1.0, 2.0]})
    first, second = make_classifier(spec, dataset), make_classifier(spec, dataset)
    first.fit(frame, labels)
    assert tuple(first.classes_) == (0, 1)
    result = probabilities(first, frame)
    second.fit(frame, 1 - labels)
    assert not np.array_equal(result, probabilities(second, frame))
    np.testing.assert_array_equal(result, probabilities(_reload(first), frame))
    with pytest.raises((TypeError, ValueError)):
        second.fit(frame.astype(pd.SparseDtype(float, 0.0)), labels)


def _forecast() -> None:
    spec = AlgorithmSpec(
        algorithm_id="native.trailing-mean",
        implementation_version=catalog.library_version("trailing-mean"),
        task="forecasting",
        capabilities=("forecast",),
        parameters={"window": 2},
    )
    forecast = ForecastSpec(
        series_column="meter", time_column="time", target="load", frequency="daily", horizon=2
    )
    with pytest.raises(ValueError):
        make_forecaster(spec.model_copy(update={"parameters": {"window": 0}}), forecast)
    with pytest.raises(ValueError):
        make_forecaster(spec, forecast.model_copy(update={"future_features": ("future",)}))
    frame = pd.DataFrame(
        {"unique_id": ["a"] * 3, "ds": pd.date_range("2024-01-01", periods=3), "y": [2, 4, 8]}
    )
    roster = pd.concat([frame, frame.assign(unique_id="b", y=[1, 1, 1])], ignore_index=True)
    model = make_forecaster(spec, forecast)
    for times in ((2, 3), (3, 2)):
        for end in times:
            model.fit(roster[roster.ds <= frame.ds.iloc[end - 1]].iloc[::-1])
            assert _reload(model).predict(2).prediction.tolist() == [3 if end == 2 else 6] * 2 + [
                1,
                1,
            ]
    for invalid in (frame.iloc[:1], roster.iloc[:-1], frame.assign(future=9)):
        with pytest.raises(ValueError):
            model.fit(invalid)
        with pytest.raises(ValueError):
            model.predict(2)
