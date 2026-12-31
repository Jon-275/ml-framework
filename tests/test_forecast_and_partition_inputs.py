"""Exercise UTC grid alignment and support checks for direct engine callers."""

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
from ml_contracts import ForecastEvaluationRecord, ForecastSpec
from ml_contracts.forecast_evidence import ForecastFold, SeriesForecastMetric
from ml_contracts.workflow import Evaluation
from ml_delivery.workflow_spec import resolve
from ml_framework.frozen_forecast import ForecastGrid, serving_grid
from ml_framework.supplied import AssignmentPair, grid, partitions


def _monthly(history_end: str) -> ForecastGrid:
    """Score a series whose fitted monthly grid starts at midnight UTC."""
    forecast = ForecastSpec(
        series_column="site",
        time_column="date",
        target="usage",
        frequency="monthly",
        horizon=1,
        backtest_windows=2,
    )
    evaluation = ForecastEvaluationRecord(
        model_id="monthly",
        run_id="run",
        artifact_sha256="a" * 64,
        policy_digest="b" * 64,
        panel_digest="c" * 64,
        score=1.0,
        expected_rows=2,
        predicted_rows=2,
        data_checks="passed",
        artifact_checks="passed",
        evaluated_at=datetime(2025, 3, 1, tzinfo=UTC),
        folds=tuple(
            ForecastFold(
                cutoff=datetime(2025, month, 1, tzinfo=UTC),
                evaluation_start=datetime(2025, month + 1, 1, tzinfo=UTC),
                evaluation_end=datetime(2025, month + 1, 1, tzinfo=UTC),
                panel_digest="d" * 64,
                training_rows=12,
                series=(SeriesForecastMetric(series_id="site", rows=1, scale=1.0, mase=1.0),),
            )
            for month in (1, 2)
        ),
    )
    return serving_grid(
        evaluation,
        forecast,
        pd.Timestamp("2025-04-01T00:00:00Z"),
        {"site"},
        {"site"},
        pd.Timestamp(history_end),
    )


def test_history_offset_crosses_month_boundary() -> None:
    """The last day in local time can be the first day in UTC."""
    assert _monthly("2025-02-28T19:00:00-05:00") == _monthly("2025-03-01T00:00:00Z")


@pytest.mark.parametrize("history", ["2025-03-01T00:00:00-05:00", "2025-03-01T00:00:00"])
def test_history_requires_utc_alignment(history: str) -> None:
    """Local midnight and naive timestamps do not establish grid membership."""
    with pytest.raises(ValueError):
        _monthly(history)


def _rule(name: str) -> Evaluation:
    """Use the same minimum support as the workflow examples."""
    path = Path(__file__).parent / "fixtures" / "workflow" / f"{name}.yaml"
    rule = resolve(path.read_bytes()).spec().evaluation
    assert isinstance(rule, Evaluation)
    return rule


@pytest.mark.parametrize("name", ["forecast", "clustering"])
def test_empty_panel(name: str) -> None:
    """Report zero support and omit every score when no rows were supplied."""
    rule = _rule(name)
    metrics = grid((), rule, "a" * 64) if name == "forecast" else partitions((), rule, "a" * 64)
    assert len(metrics) == 2
    for metric in metrics:
        assert metric.status == "undefined" and metric.reason == "Insufficient support"
        assert metric.support.rows == metric.support.units == metric.support.groups == 0
        assert metric.candidate is metric.baseline is metric.gain is None
        if name == "forecast":
            assert metric.support.series == 0


@pytest.mark.parametrize("last", [(), (1.0, 2.0)])
def test_ragged_coordinates(last: tuple[float, ...]) -> None:
    """Withhold silhouette but keep label agreement when a later row differs in width."""
    rule = _rule("clustering")
    rows = tuple(
        AssignmentPair(
            key=f"key{i}",
            entity=f"site{i}",
            cutoff=datetime(2025, 1, 1, tzinfo=UTC),
            candidate=f"a{i % 2}",
            reference=f"b{i % 2}",
            coordinates=(float(i),) if i < 11 else last,
        )
        for i in range(12)
    )
    silhouette, agreement = partitions(rows, rule, "a" * 64)
    assert silhouette.status == "undefined" and silhouette.reason == "Insufficient support"
    assert agreement.status == "available" and agreement.candidate == 1.0
