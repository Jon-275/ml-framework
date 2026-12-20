"""Reopen pinned jobs after failure and an intervening generation change."""

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from ml_adapters import SnapshotStore
from ml_adapters.control import RunJournal
from ml_adapters.duckdb_store import connect_duckdb
from ml_adapters.predictions import PredictionStore
from ml_contracts import canonical_digest
from ml_delivery.cli import main
from ml_delivery.demo import demo_model, demo_policy, synthetic_dataset
from ml_delivery.public_data import freeze_public
from ml_delivery.releases import freeze_reference, promote_run
from ml_delivery.runner import run_experiment, runtime_digest
from ml_delivery.serving import ActiveScoreResult, score_active, score_with_detail


def test_restart_and_legacy_readback(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The next winner never receives a job originally accepted by its predecessor."""
    spec, _ = synthetic_dataset(300)
    model = demo_model(spec)
    policy = demo_policy(10).model_copy(update={"bootstrap_resamples": 200})
    snapshots = []
    for i, name in enumerate(("first", "next")):
        _, frame = synthetic_dataset(300, seed=7 + i)
        frame["account_id"] += 10000 * i
        frame["observed_at"] += timedelta(days=i)
        frame["renewed"] = (frame.usage * (1 - 2 * i) > 0).astype("int64")
        snap = freeze_public(tmp_path, spec, frame, {"i": i}, datetime(2024, 1, 1, tzinfo=UTC))[
            "csv_snapshot"
        ]
        snapshots.append(snap)
        if i == 0:
            run_experiment(tmp_path, model, policy, snap, "draft")
            model = freeze_reference(tmp_path, model, policy, "draft")
        run_experiment(tmp_path, model, policy, snap, name)
    first = promote_run(tmp_path, model, policy, "first")
    assert first.active and first.active.generation == 1
    args = (tmp_path, model.model_id, snapshots[0])
    current = score_active(*args, "complete")
    db = tmp_path / "control.sqlite"
    jobs = {
        "after-pin": (RunJournal, "begin", False),
        "after-write": (PredictionStore, "write", True),
        "before-finish": (RunJournal, "finish", False),
        "after-finish": (RunJournal, "finish", True),
    }
    for run, (owner, method, committed) in jobs.items():
        original = getattr(owner, method)

        def stop(*a: Any, committed: bool = committed, original: Any = original, **kw: Any) -> None:
            if committed:
                original(*a, **kw)
            raise OSError("lost reply")

        with (
            patch.object(owner, method, autospec=True, side_effect=stop),
            pytest.raises(OSError, match="lost reply"),
        ):
            score_active(*args, run)
    replacement = promote_run(tmp_path, model, policy, "next")
    assert replacement.active and replacement.active.generation == 2
    assert score_active(*args, "fresh").active == replacement.active
    for run in jobs:
        with pytest.raises(ValueError, match="pins different"):
            score_active(tmp_path, model.model_id, snapshots[1], run)
        capsys.readouterr()
        assert (
            main(
                [
                    "--workspace",
                    str(tmp_path),
                    "score-active",
                    "--model-id",
                    model.model_id,
                    "--snapshot",
                    snapshots[0],
                    "--run-id",
                    run,
                ]
            )
            == 0
        )
        reopened = ActiveScoreResult.model_validate_json(capsys.readouterr().out)
        assert reopened == score_active(*args, run)
        assert reopened.active == first.active
        assert reopened.prediction_digest == current.prediction_digest
        with sqlite3.connect(db) as conn:
            assert conn.execute(
                "SELECT state FROM attempts WHERE run_id=? ORDER BY attempt", [run]
            ).fetchall() == ([("failed",)] if run in ("after-write", "before-finish") else []) + [
                ("succeeded",)
            ]
        with connect_duckdb(tmp_path / "analytics.duckdb", read_only=True) as analytics:
            assert analytics.execute(
                "SELECT count(*) FROM prediction_sets WHERE run_id=?", [run]
            ).fetchone() == (1,)
            assert analytics.execute(
                "SELECT count(*) FROM prediction_rows WHERE run_id=?", [run]
            ).fetchone() == (300,)
    assert score_active(*args, "complete") == current

    assert main(["--workspace", str(tmp_path), "status", "--run-id", "complete"]) == 0
    assert json.loads(capsys.readouterr().out)["kind"] == "active-score"

    # Reconstruct the legacy pin, journal binding and unchanged result, never invent detail.
    manifest, _ = SnapshotStore(tmp_path / "snapshots").load(snapshots[0])
    old = canonical_digest(
        {
            "model_id": model.model_id,
            "snapshot": manifest.digest(),
            "origin": None,
            "runtime": runtime_digest(),
        }
    )
    binding = canonical_digest(
        {"input": old, "active": first.active.digest(), "runtime": current.runtime_digest}
    )
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE scoring_pins SET input_binding=? WHERE run_id='complete'", [old])
        conn.execute(
            "UPDATE runs SET binding=?,result_json=? WHERE run_id='complete'",
            [binding, current.model_dump_json()],
        )
    history = score_with_detail(*args, "complete")
    assert history.result == current and history.detail is None
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT result_json FROM runs WHERE run_id='complete'").fetchone() == (
            current.model_dump_json(),
        )

    assert main(["--workspace", str(tmp_path), "status", "--run-id", "complete"]) == 0
    assert json.loads(capsys.readouterr().out)["kind"] == "active-score"

    # Losing a pin or colliding with a training ID cannot grant the new generation that ID.
    with sqlite3.connect(db) as conn:
        conn.execute("DELETE FROM scoring_pins WHERE run_id='after-finish'")
    for run in ("after-finish", "first"):
        with pytest.raises(ValueError, match="lost its scoring pin"):
            score_active(*args, run)
        with sqlite3.connect(db) as conn:
            assert not conn.execute("SELECT 1 FROM scoring_pins WHERE run_id=?", [run]).fetchall()


@pytest.mark.parametrize("fault", ["skip", "result", "pin"])
def test_silent_score_loss_rolls_back(tmp_path: Path, fault: str) -> None:
    from contextlib import closing

    from examples.score_batch import demonstrate

    request = demonstrate(tmp_path)
    args = (tmp_path, str(request["model"]), str(request["snapshot"]), "silent")
    sql = {
        "skip": """BEFORE INSERT ON scoring_pins WHEN NEW.run_id='silent'
                BEGIN SELECT RAISE(IGNORE); END""",
        "result": """AFTER UPDATE ON runs WHEN NEW.run_id='silent' AND NEW.state='succeeded'
                  BEGIN UPDATE runs SET result_json=NULL WHERE run_id='silent'; END""",
        "pin": """AFTER UPDATE ON attempts WHEN NEW.run_id='silent' AND NEW.state='succeeded'
                  BEGIN DELETE FROM scoring_pins WHERE run_id='silent'; END""",
    }
    with closing(sqlite3.connect(tmp_path / "control.sqlite")) as db:
        db.execute("CREATE TRIGGER fault " + sql[fault])
        with pytest.raises(ValueError, match="scoring"):
            score_with_detail(*args)
        assert not db.execute(
            "SELECT 1 FROM runs WHERE run_id='silent' AND state='succeeded'"
        ).fetchone()
        assert bool(db.execute("SELECT 1 FROM scoring_pins WHERE run_id='silent'").fetchone()) == (
            fault != "skip"
        )
        db.execute("DROP TRIGGER fault")
    clean = score_with_detail(*args)
    assert clean.result.prediction_rows == 8 and clean == score_with_detail(*args)
