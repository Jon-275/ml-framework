"""Public-bike activation/rollback plus a genuine progressive forecasting replay."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from ml_adapters import SnapshotStore
from ml_adapters.registry import ReleaseRegistry
from ml_contracts import RetrainingConfig
from ml_delivery.forecast_demo import forecast_model, forecast_policy, prepare_forecast_demo
from ml_delivery.models import public_model, public_policy
from ml_delivery.public_data import prepare_public
from ml_delivery.releases import promote_run
from ml_delivery.runner import runtime_digest
from ml_delivery.scheduling import Scheduler, ScheduleSpec
from ml_delivery.serving import score_active
from ml_delivery.tabular_runner import run_tabular
from ml_framework.forecasting import BacktestPlan

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=ROOT / "work/automation-demo")
    parser.add_argument("--bike-archive", type=Path, default=ROOT / "data/raw/bike-sharing.zip")
    args = parser.parse_args()
    # A new runtime gets a new demonstration workspace rather than editing old evidence.
    root = args.workspace / runtime_digest()[:12]
    root.mkdir(parents=True, exist_ok=True)
    cli = str(Path(sys.executable).parent / "ml-delivery")

    def command(*parts: str) -> object:
        response = subprocess.run([cli, *parts], text=True, capture_output=True, check=True)
        return json.loads(response.stdout)

    workspace = root / "bike"
    prepared = prepare_public(workspace, "bike", args.bike_archive)
    snapshot = prepared["database_snapshot"]
    spec = SnapshotStore(workspace / "snapshots").load(snapshot)[0].spec
    weak = public_model(spec, "random-forest-regressor")
    policy = public_policy(weak)
    run_tabular(workspace, weak, snapshot, "initial-forest", policy)
    first = promote_run(workspace, weak, policy, "initial-forest")
    assert first.activated
    before = score_active(workspace, weak.model_id, snapshot, "batch-before")
    strong = public_model(spec, "ridge")
    schedule = ScheduleSpec(
        schedule_id="bike-daily",
        model=strong,
        policy=policy,
        source_snapshot=snapshot,
        starts_at=datetime(2013, 1, 1, tzinfo=UTC),
        timezone="UTC",
        local_hour=0,
    )
    config = root / "bike-schedule.json"
    config.write_text(schedule.model_dump_json(indent=2) + "\n")
    command("--workspace", str(workspace), "schedule-add", "--config", str(config))
    outcomes = command(
        "--workspace", str(workspace), "schedule-tick", "--at", "2013-01-03T00:00:00Z"
    )
    assert outcomes[0]["state"] == "succeeded" and outcomes[0]["release"]["activated"]
    second = ReleaseRegistry(workspace / "control.sqlite").active(strong.model_id)
    assert second.generation == 2
    assert score_active(workspace, strong.model_id, snapshot, "batch-before") == before
    after = command(
        "--workspace",
        str(workspace),
        "score-active",
        "--model-id",
        strong.model_id,
        "--snapshot",
        snapshot,
        "--run-id",
        "batch-after",
    )
    assert after["active"]["release_id"] == second.release_id
    skipped = command(
        "--workspace",
        str(workspace),
        "schedule-run",
        "--schedule-id",
        schedule.schedule_id,
        "--at",
        "2013-01-04T00:00:00Z",
    )
    assert skipped[0]["state"] == "skipped_no_data"
    assert (
        command(
            "--workspace",
            str(workspace),
            "schedule-run",
            "--schedule-id",
            schedule.schedule_id,
            "--at",
            "2013-01-04T00:00:00Z",
        )
        == []
    )
    restored = command(
        "--workspace",
        str(workspace),
        "rollback",
        "--model-id",
        strong.model_id,
        "--operation-id",
        "demo-rollback",
    )
    assert restored["active"]["release_id"] == first.active.release_id
    assert (
        command(
            "--workspace",
            str(workspace),
            "rollback",
            "--model-id",
            strong.model_id,
            "--operation-id",
            "demo-rollback",
        )
        == restored
    )
    # Starting a paused foreground loop for one tick exercises start/status/stop
    # without installing or leaving a background service.
    command("--workspace", str(workspace), "schedule-pause", "--schedule-id", schedule.schedule_id)
    command("--workspace", str(workspace), "schedule-start", "--max-ticks", "1")
    command("--workspace", str(workspace), "schedule-stop")
    bike_status = command("--workspace", str(workspace), "schedule-status")
    assert not bike_status["enabled"]
    print(
        "Public bike: automatic replacement, pinned scoring, skip and rollback passed.",
        flush=True,
    )
    forecast_workspace = root / "forecast"
    panel = prepare_forecast_demo(forecast_workspace, series=2, periods=1104)
    source = panel["database_snapshot"]
    forecast_spec = SnapshotStore(forecast_workspace / "snapshots").load(source)[0].spec
    forecast = forecast_model(forecast_spec, "mlforecast-random-forest", windows=2)
    forecast_schedule = ScheduleSpec(
        schedule_id="forecast-daily",
        model=forecast,
        # Two synthetic series score about 48 rows a day: size the promotion test to it.
        policy=forecast_policy(min_events=24),
        source_snapshot=source,
        starts_at=datetime(2020, 2, 4, tzinfo=UTC),
        timezone="UTC",
        local_hour=0,
        mode="historical-replay",
        forecast_plan=BacktestPlan(audit_steps=24),
        # Each replayed day adds two labelled rows (one per series).
        retraining=RetrainingConfig(min_samples=1),
    )
    worker = Scheduler(forecast_workspace)
    worker.register(forecast_schedule)
    replay = worker.tick(forecast_schedule.starts_at)
    replay += worker.tick(forecast_schedule.starts_at + timedelta(days=1))
    assert all(row["state"] == "succeeded" for row in replay)
    assert replay[0]["release"]["activated"]
    assert all(row["simulated_due"] and row["completed_at"] for row in replay)
    report = {
        "status": "passed",
        "runtime_digest": runtime_digest(),
        "bike_occurrences": bike_status["occurrences"],
        "bike_initial": first.model_dump(mode="json"),
        "bike_promoted": outcomes[0]["release"],
        "bike_rollback": restored,
        "batch_before": before.model_dump(mode="json"),
        "batch_after": after,
        "forecast_replay": replay,
        "forecast_status": worker.status(),
        "scope": "local historical demo; exact artifacts; global final audit excluded",
    }
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        "Forecast replay: progressive data and automatic activation passed.",
        flush=True,
    )
    print("Report:", root / "report.json", flush=True)


if __name__ == "__main__":
    main()
