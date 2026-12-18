"""Small Python API forecasting example; run from the project root."""

from pathlib import Path

from ml_adapters import SnapshotStore
from ml_delivery.forecast_demo import forecast_model, forecast_policy, prepare_forecast_demo
from ml_delivery.forecast_runner import run_forecast
from ml_framework.forecasting import BacktestPlan

workspace = Path("work/python-forecast")
prepared = prepare_forecast_demo(workspace)
snapshot = prepared["database_snapshot"]
spec = SnapshotStore(workspace / "snapshots").load(snapshot)[0].spec
for algorithm in ("autoets", "mlforecast-random-forest"):
    result = run_forecast(
        workspace,
        forecast_model(spec, algorithm),
        forecast_policy(),
        snapshot,
        "python-" + algorithm,
        BacktestPlan(audit_steps=168),
    )
    print(algorithm, result.candidate.score, result.baseline.score, result.decision.status)
