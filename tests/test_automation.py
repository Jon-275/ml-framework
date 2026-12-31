import json
import sqlite3
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import NoReturn

import numpy as np
import pandas as pd
import pytest
from ml_adapters import SnapshotStore
from ml_adapters.control import CONTROL_VERSION, RunJournal, coordinator_lock
from ml_adapters.registry import ReleaseRegistry
from ml_contracts import DatasetSpec, ModelContract, RetrainingConfig, RetrainingNotice
from ml_delivery.models import public_model, public_policy
from ml_delivery.public_data import freeze_public
from ml_delivery.releases import freeze_reference, promote_run, rollback
from ml_delivery.scheduling import Scheduler, ScheduleSpec, due_on
from ml_delivery.serving import score_active
from ml_delivery.tabular_runner import run_tabular
from ml_framework.data import split_dataset


def setup(
    root: Path, algorithm: str = "ridge", *, draft: bool = False
) -> tuple[str, ModelContract, pd.DataFrame]:
    """Freeze a synthetic regression dataset under ``root``; return its snapshot, model, rows."""
    rng = np.random.default_rng(7)
    n = 220
    frame = pd.DataFrame(
        {
            "row_id": np.arange(n),
            "observed_at": pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC"),
            "x": rng.normal(size=n),
            "z": rng.normal(size=n),
        }
    )
    frame["target"] = 3 * frame.x + rng.normal(0, 0.1, n)
    spec = DatasetSpec.model_validate_json(
        json.dumps(
            {
                "dataset_id": "automation-regression",
                "columns": [
                    {"name": "row_id", "dtype": "integer"},
                    {"name": "observed_at", "dtype": "datetime"},
                    {"name": "x", "dtype": "float"},
                    {"name": "z", "dtype": "float"},
                    {"name": "target", "dtype": "float", "availability": "after_outcome"},
                ],
                "features": ["x", "z"],
                "target": "target",
                "primary_key": ["row_id"],
                "time_column": "observed_at",
                "split": {"strategy": "temporal"},
            }
        )
    )
    prepared = freeze_public(
        root, spec, frame, {"fixture": "automation"}, frame.observed_at.max().to_pydatetime()
    )
    model = public_model(spec, algorithm)
    if not draft:
        policy = public_policy(model, min_events=20)
        run_tabular(root, model, prepared["database_snapshot"], "reference", policy)
        model = freeze_reference(root, model, policy, "reference")
    return prepared["database_snapshot"], model, frame


def weak_model(model: ModelContract) -> ModelContract:
    """``model`` with a one-tree, depth-one forest, so a stronger model can replace it."""
    data = model.model_dump(mode="json")
    data["algorithm"]["parameters"] = {"n_estimators": 1, "max_depth": 1}
    return ModelContract.model_validate_json(json.dumps(data))


def test_activate_compare_tie_rollback_and_batch_pin(tmp_path: Path) -> None:
    """Activate compare tie rollback and batch pin."""
    snapshot, weak, _ = setup(tmp_path, "random-forest-regressor")
    weak = weak_model(weak)
    policy = public_policy(weak, min_events=20)
    run_tabular(tmp_path, weak, snapshot, "weak", policy)
    first = promote_run(tmp_path, weak, policy, "weak")
    assert first.activated and first.active is not None and first.active.generation == 1
    assert first.candidate is not None
    scored = score_active(tmp_path, weak.model_id, snapshot, "pinned-batch")
    strong = weak.model_copy(update={"algorithm": public_model(weak.dataset, "ridge").algorithm})
    run_tabular(tmp_path, strong, snapshot, "strong", policy)
    second = promote_run(tmp_path, strong, policy, "strong")
    assert second.activated and second.active is not None and second.active.generation == 2
    assert second.reference_evaluation is not None and second.candidate is not None
    assert second.reference_evaluation.artifact_sha256 == first.candidate.artifact_sha256
    assert second.reference_evaluation.panel_digest == second.candidate.evaluation.panel_digest
    assert score_active(tmp_path, strong.model_id, snapshot, "pinned-batch") == scored
    new_batch = score_active(tmp_path, strong.model_id, snapshot, "new-batch")
    assert new_batch.active == second.active
    run_tabular(tmp_path, strong, snapshot, "tie", policy)
    tied = promote_run(tmp_path, strong, policy, "tie")
    assert (
        not tied.activated and tied.decision is not None and tied.decision.reason == "same_artifact"
    )
    assert ReleaseRegistry(tmp_path / "control.sqlite").active(strong.model_id) == second.active
    # A direct registry call cannot reactivate an isolated predecessor.
    from unittest.mock import patch

    from ml_adapters.registry import ActiveModel, ReleaseReceipt
    from ml_contracts import canonical_digest

    registry = ReleaseRegistry(tmp_path / "control.sqlite")
    prior = first.candidate
    isolated = weak.algorithm.model_copy(update={"algorithm_id": "lightgbm.lgbm-regressor"})
    blocked = prior.model_copy(update={"model": weak.model_copy(update={"algorithm": isolated})})
    after = ActiveModel(
        model_id=strong.model_id,
        generation=3,
        release_id=prior.release_id,
        predecessor_id=second.active.release_id,
    )
    request = ReleaseReceipt(
        operation_id="undo",
        action="rollback",
        decision=None,
        active=after,
        activated=True,
        candidate=None,
        reference_evaluation=None,
    )
    binding = canonical_digest({"model_id": strong.model_id, "action": "rollback"})
    with (
        patch.object(registry, "authorized_release", return_value=blocked),
        pytest.raises(ValueError, match="lightgbm is unavailable"),
    ):
        registry.apply(request, binding, second.active)
    assert registry.receipt("undo", binding) is None
    assert registry.active(strong.model_id) == second.active
    restored = rollback(tmp_path, strong.model_id, "rollback-one")
    assert restored.active is not None
    assert restored.active.release_id == first.active.release_id
    assert restored.active.generation == 3
    assert rollback(tmp_path, strong.model_id, "rollback-one") == restored
    assert promote_run(tmp_path, strong, policy, "strong") == second
    assert ReleaseRegistry(tmp_path / "control.sqlite").active(strong.model_id) == restored.active


def test_invalid_artifact_or_policy_cannot_change_active(tmp_path: Path) -> None:
    """Invalid artifact or policy cannot change active."""
    snapshot, model, _ = setup(tmp_path)
    policy = public_policy(model, min_events=20)
    run_tabular(tmp_path, model, snapshot, "first", policy)
    first = promote_run(tmp_path, model, policy, "first")
    assert first.candidate is not None
    changed = policy.model_copy(update={"minimum_improvement": 1.0})
    with pytest.raises(ValueError, match="policy"):
        promote_run(tmp_path, model, changed, "first", "changed-policy")
    (tmp_path / "artifacts" / (first.candidate.artifact_sha256 + ".joblib")).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="artifact bytes"):
        promote_run(tmp_path, model, policy, "first", "corrupt")
    assert ReleaseRegistry(tmp_path / "control.sqlite").active(model.model_id) == first.active


def schedule(
    root: Path, first_due: datetime | None = None, **updates: object
) -> tuple[ScheduleSpec, pd.DataFrame]:
    """A daily historical-replay schedule over :func:`setup`'s data, with ``updates`` applied."""
    snapshot, model, frame = setup(root, draft=True)
    data: dict[str, object] = {
        "schedule_id": "daily-demo",
        "model": model,
        "policy": public_policy(model, min_events=20),
        "source_snapshot": snapshot,
        "starts_at": datetime(2020, 5, 1, tzinfo=UTC),
        "timezone": "UTC",
        "local_hour": 0,
        "mode": "historical-replay",
        # Any new label retrains: these tests replay one day of rows at a time.
        "retraining": RetrainingConfig(min_samples=1, backoff_jitter=0),
    }
    data.update(updates)
    spec = ScheduleSpec.model_validate(data)
    assert spec.policy is not None
    released = Scheduler(root)._snapshot(spec, first_due or spec.starts_at)
    assert released is not None
    run_tabular(root, model, released, "schedule-reference", spec.policy)
    model = freeze_reference(root, model, spec.policy, "schedule-reference")
    return spec.model_copy(update={"model": model}), frame


def _mapping(value: object) -> dict[str, object]:
    """``value`` narrowed to a JSON-like object (a dict); fails the test otherwise."""
    assert isinstance(value, dict), value
    return value


class FakeClock:
    """The scheduler's injected wall clock; only the test moves it."""

    def __init__(self) -> None:
        """Start at a fixed instant."""
        self.now = datetime(2026, 3, 2, tzinfo=UTC)

    def __call__(self) -> datetime:
        """The current fake time."""
        return self.now

    def advance(self, seconds: float) -> None:
        """Move forward by ``seconds``."""
        self.now += timedelta(seconds=seconds)


@pytest.mark.parametrize(
    "day,expected",
    [
        (date(2024, 3, 10), "2024-03-10T10:00:00+00:00"),
        (date(2024, 11, 3), "2024-11-03T08:30:00+00:00"),
    ],
)
def test_daily_dst_uses_first_valid_minute_and_earlier_fold(
    tmp_path: Path, day: date, expected: str
) -> None:
    """A skipped local time runs at its first valid minute; a repeated one at the earlier fold."""
    spec, _ = schedule(
        tmp_path,
        timezone="America/Los_Angeles",
        local_hour=2 if day.month == 3 else 1,
        local_minute=30,
    )
    assert due_on(day, spec).isoformat() == expected


def test_missed_runs_coalesce_and_replay_excludes_future_and_global_audit(tmp_path: Path) -> None:
    """Missed runs coalesce and replay excludes future and global audit."""
    spec, frame = schedule(tmp_path, first_due=datetime(2020, 5, 4, tzinfo=UTC))
    scheduler = Scheduler(tmp_path)
    scheduler.register(spec)
    at = spec.starts_at + timedelta(days=3)
    outcomes = scheduler.tick(at)
    assert len(outcomes) == 1 and outcomes[0]["state"] == "succeeded"
    status = scheduler.status()
    occurrences = status["occurrences"]
    assert len(occurrences) == 4
    assert [item["state"] for item in occurrences] == ["coalesced"] * 3 + ["succeeded"]
    assert sum(item["missed"] is True for item in occurrences) == 3
    assert scheduler.tick(at) == []
    assert outcomes[0]["simulated_due"] == at.isoformat()
    occurrence = occurrences[-1]
    snapshot_id = occurrence["snapshot_id"]
    assert isinstance(snapshot_id, str)
    manifest, released = SnapshotStore(tmp_path / "snapshots").load(snapshot_id)
    assert released.observed_at.max() <= at
    assert (
        released.observed_at.max() < split_dataset(frame, spec.model.dataset).test.observed_at.min()
    )
    active = ReleaseRegistry(tmp_path / "control.sqlite").active(spec.model.model_id)
    assert active is not None
    # After all development observations have been released, unchanged data skips.
    scheduler.tick(datetime(2021, 1, 1, tzinfo=UTC))
    after = scheduler.tick(datetime(2021, 1, 2, tzinfo=UTC))
    assert after[0]["state"] == "skipped_no_data"


def make_ridge_pipeline(spec: object, dataset: DatasetSpec) -> object:
    """An old-style ``factory=`` plug-in: the dataset's preprocessor, then ridge."""
    from ml_framework.preprocessing import make_preprocessor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline

    return Pipeline([("features", make_preprocessor(dataset)), ("estimator", Ridge())])


@pytest.mark.parametrize(
    ("kind", "second_state"), [("factory", "succeeded"), ("estimator", "skipped_no_data")]
)
def test_an_unchanged_schedule_retrains_a_factory_plugin_and_skips_an_estimator_one(
    tmp_path: Path, kind: str, second_state: str
) -> None:
    """A factory= plug-in is retrained on every occurrence; an estimator= one keeps the skip.

    The run journal never reuses a factory plug-in's run (``not_reusable``), so the
    scheduler does not skip its occurrence for unchanged inputs either.
    """
    from ml_framework import algorithm_catalog
    from ml_framework.model_registry import AlgorithmRegistration, register_algorithm

    algorithm_id = f"{kind}-ridge"
    if kind == "factory":
        with pytest.deprecated_call():
            register_algorithm(
                AlgorithmRegistration(
                    algorithm_id=algorithm_id, task="regression", factory=make_ridge_pipeline
                )
            )
    else:
        register_algorithm(
            AlgorithmRegistration(
                algorithm_id=algorithm_id,
                task="regression",
                estimator="sklearn.linear_model:Ridge",
                defaults={"alpha": 1.0},
            )
        )
    try:
        spec, _ = schedule(
            tmp_path,
            first_due=datetime(2021, 1, 1, tzinfo=UTC),
            retraining=RetrainingConfig(min_samples=0, backoff_jitter=0),
        )
        data = spec.model.model_dump(mode="json")
        data["algorithm"]["algorithm_id"] = algorithm_id
        data["algorithm"]["parameters"] = {}
        model = ModelContract.model_validate_json(json.dumps(data))
        spec = spec.model_copy(update={"model": model})
        scheduler = Scheduler(tmp_path)
        scheduler.register(spec)
        first = scheduler.tick(datetime(2021, 1, 1, tzinfo=UTC))
        assert first[-1]["state"] == "succeeded"
        second = scheduler.tick(datetime(2021, 1, 2, tzinfo=UTC))
        assert second[0]["state"] == second_state
        if kind == "factory":
            # Each occurrence has its own run id (the occurrence id), so the second
            # trains fresh and its promotion (inside a succeeded occurrence) ran.
            assert second[0]["run_id"] != first[-1]["run_id"]
            assert (
                RunJournal(tmp_path / "control.sqlite").status(str(second[0]["run_id"]))["attempts"]
                == 1
            )
    finally:
        algorithm_catalog.unregister(algorithm_id)


def test_retry_after_activation_commit_does_not_retrain_or_activate_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retry after activation commit does not retrain or activate twice."""
    spec, _ = schedule(tmp_path)
    clock = FakeClock()
    scheduler = Scheduler(tmp_path, clock=clock)
    scheduler.register(spec)
    original = scheduler.checkpoint

    def interrupted(key: str, stage: str, snapshot_id: str | None = None) -> None:
        """Checkpoint as usual, but fail just after the activation is committed."""
        if stage == "activation_recorded":
            raise RuntimeError("injected interruption after active commit")
        return original(key, stage, snapshot_id)

    monkeypatch.setattr(scheduler, "checkpoint", interrupted)
    first = scheduler.tick(spec.starts_at)
    assert first[0]["state"] == "failed"
    active = ReleaseRegistry(tmp_path / "control.sqlite").active(spec.model.model_id)
    assert active is not None and active.generation == 1
    key = first[0]["occurrence_id"]
    assert isinstance(key, str)
    monkeypatch.setattr(scheduler, "checkpoint", original)
    assert Scheduler(tmp_path, clock=clock).tick(spec.starts_at) == []  # backing off
    clock.advance(spec.retraining.backoff_initial_seconds)
    recovered = Scheduler(tmp_path, clock=clock).tick(spec.starts_at)
    assert recovered[0]["state"] == "succeeded"
    assert ReleaseRegistry(tmp_path / "control.sqlite").active(spec.model.model_id) == active
    assert RunJournal(tmp_path / "control.sqlite").status(key)["attempts"] == 1
    assert scheduler.status()["occurrences"][0]["attempts"] == 2
    assert len(scheduler.status()["attempts"]) == 2


def test_failures_are_bounded_and_coordinator_is_exclusive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failures are bounded and coordinator is exclusive."""
    spec, _ = schedule(
        tmp_path, retraining=RetrainingConfig(min_samples=1, max_attempts=2, backoff_jitter=0)
    )
    clock = FakeClock()
    scheduler = Scheduler(tmp_path, clock=clock)
    scheduler.register(spec)

    def broken(*args: object) -> NoReturn:
        """Fail every snapshot preparation."""
        raise RuntimeError("injected preparation failure")

    monkeypatch.setattr(scheduler, "_snapshot", broken)
    assert scheduler.tick(spec.starts_at)[0]["state"] == "failed"
    clock.advance(spec.retraining.backoff_initial_seconds)
    assert scheduler.tick(spec.starts_at)[0]["state"] == "failed"
    clock.advance(spec.retraining.backoff_max_seconds)
    assert scheduler.tick(spec.starts_at) == []
    (occurrence,) = scheduler.status()["occurrences"]
    assert occurrence["attempts"] == 2
    assert occurrence["code"] == "attempts_exhausted"
    with coordinator_lock(tmp_path / "scheduler"):
        with pytest.raises(RuntimeError, match="another job"):
            scheduler.tick(spec.starts_at)


def test_stop_disable_and_explicit_schedule_replacement(tmp_path: Path) -> None:
    """Stop disable and explicit schedule replacement."""
    spec, _ = schedule(tmp_path)
    scheduler = Scheduler(tmp_path)
    scheduler.register(spec)
    scheduler.register(spec)
    assert scheduler.running(True)
    assert not scheduler.running(False)
    scheduler.enable(spec.schedule_id, False)
    assert scheduler.tick(spec.starts_at) == []
    scheduler.enable(spec.schedule_id, True)
    changed = spec.model_copy(update={"local_hour": 1})
    with pytest.raises(ValueError, match="replace explicitly"):
        scheduler.register(changed)
    scheduler.register(changed, replace=True)
    assert scheduler.status()["schedules"][0]["next_due"] == "2020-05-01T01:00:00+00:00"


def test_control_migrates_old_run_database_without_losing_evidence(tmp_path: Path) -> None:
    """Control migrates old run database without losing evidence."""
    path = tmp_path / "legacy.sqlite"
    with sqlite3.connect(path) as conn:
        conn.executescript(
            "CREATE TABLE runs (run_id TEXT PRIMARY KEY,binding TEXT,state "
            "TEXT,attempts INTEGER,result_json TEXT,error TEXT); CREATE "
            "TABLE attempts(run_id TEXT,attempt INTEGER,state "
            "TEXT,started_at TEXT,finished_at TEXT,error TEXT); INSERT INTO "
            "runs VALUES ('old','binding','succeeded',1,'{}',NULL); PRAGMA "
            "user_version=1;"
        )
    journal = RunJournal(path)
    assert journal.completed("old") == "{}"
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == CONTROL_VERSION
        assert (
            conn.execute("SELECT count(*) FROM sqlite_master WHERE name='scoring_pins'").fetchone()[
                0
            ]
            == 1
        )


def test_temporal_prefix_training_cutoff_never_moves_backwards(tmp_path: Path) -> None:
    """Temporal prefix training cutoff never moves backwards."""
    _, model, frame = setup(tmp_path)
    cutoffs = [
        split_dataset(frame.iloc[:n], model.dataset).train.observed_at.max() for n in range(80, 160)
    ]
    assert cutoffs == sorted(cutoffs)


def test_interrupted_active_batch_keeps_pin_after_activation_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interrupted active batch keeps pin after activation changes."""
    snapshot, weak, _ = setup(tmp_path, "random-forest-regressor")
    weak = weak_model(weak)
    policy = public_policy(weak, min_events=20)
    run_tabular(tmp_path, weak, snapshot, "weak", policy)
    first = promote_run(tmp_path, weak, policy, "weak")
    original = RunJournal.finish

    def interrupted(
        self: RunJournal,
        run_id: str,
        attempt: int,
        result_json: str,
        *,
        scoring: tuple[str, str, str] | None = None,
    ) -> None:
        """Record completions as usual, except the pending batch's, which is interrupted."""
        if run_id == "pending-score":
            raise RuntimeError("injected batch completion interruption")
        original(self, run_id, attempt, result_json, scoring=scoring)

    monkeypatch.setattr(RunJournal, "finish", interrupted)
    with pytest.raises(RuntimeError, match="batch completion"):
        score_active(tmp_path, weak.model_id, snapshot, "pending-score")
    monkeypatch.setattr(RunJournal, "finish", original)
    strong = weak.model_copy(update={"algorithm": public_model(weak.dataset, "ridge").algorithm})
    run_tabular(tmp_path, strong, snapshot, "strong", policy)
    second = promote_run(tmp_path, strong, policy, "strong")
    assert second.activated
    recovered = score_active(tmp_path, strong.model_id, snapshot, "pending-score")
    assert recovered.active == first.active
    assert RunJournal(tmp_path / "control.sqlite").status("pending-score")["attempts"] == 2


def test_corrupt_predecessor_cannot_be_rolled_back_to(tmp_path: Path) -> None:
    """Corrupt predecessor cannot be rolled back to."""
    snapshot, weak, _ = setup(tmp_path, "random-forest-regressor")
    weak = weak_model(weak)
    policy = public_policy(weak, min_events=20)
    run_tabular(tmp_path, weak, snapshot, "weak", policy)
    first = promote_run(tmp_path, weak, policy, "weak")
    strong = weak.model_copy(update={"algorithm": public_model(weak.dataset, "ridge").algorithm})
    run_tabular(tmp_path, strong, snapshot, "strong", policy)
    second = promote_run(tmp_path, strong, policy, "strong")
    assert first.candidate is not None
    (tmp_path / "artifacts" / (first.candidate.artifact_sha256 + ".joblib")).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="artifact bytes"):
        rollback(tmp_path, strong.model_id, "bad-rollback")
    assert ReleaseRegistry(tmp_path / "control.sqlite").active(strong.model_id) == second.active


def test_workspace_job_lock_blocks_a_second_process(tmp_path: Path) -> None:
    """The workspace job lock is reentrant in-process and refuses another process."""
    import subprocess
    import sys

    from ml_adapters.control import model_job_lock

    with model_job_lock(tmp_path):
        with model_job_lock(tmp_path):
            pass
        script = (
            "import sys\nfrom pathlib import Path\n"
            "from ml_adapters.control import model_job_lock\n"
            "with model_job_lock(Path(sys.argv[1])):\n    pass\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script, str(tmp_path)], text=True, capture_output=True
        )
        assert result.returncode != 0
        assert "another job" in result.stderr


def test_manual_due_uses_existing_logical_occurrence(tmp_path: Path) -> None:
    """Manual due uses existing logical occurrence."""
    spec, _ = schedule(tmp_path)
    worker = Scheduler(tmp_path)
    worker.register(spec)
    first = worker.tick(spec.starts_at, spec.schedule_id)
    assert first[0]["state"] == "succeeded"
    assert worker.tick(spec.starts_at, spec.schedule_id) == []
    assert len(worker.status()["occurrences"]) == 1
    with pytest.raises(ValueError, match="unknown schedule"):
        worker.tick(spec.starts_at, "missing-schedule")


def test_incompatible_incumbent_history_cannot_silently_reset_to_baseline(tmp_path: Path) -> None:
    """Incompatible incumbent history cannot silently reset to baseline."""
    snapshot, model, frame = setup(tmp_path)
    policy = public_policy(model, min_events=20)
    run_tabular(tmp_path, model, snapshot, "later", policy)
    later = promote_run(tmp_path, model, policy, "later")
    earlier_frame = frame.iloc[:180].copy()
    earlier = freeze_public(
        tmp_path,
        model.dataset,
        earlier_frame,
        {"fixture": "earlier"},
        earlier_frame.observed_at.max().to_pydatetime(),
    )
    run_tabular(tmp_path, model, earlier["database_snapshot"], "earlier", policy)
    with pytest.raises(ValueError, match="overlaps candidate validation"):
        promote_run(tmp_path, model, policy, "earlier")
    assert ReleaseRegistry(tmp_path / "control.sqlite").active(model.model_id) == later.active


def test_disabled_policy_trains_without_activation_or_spurious_retries(tmp_path: Path) -> None:
    """Disabled policy trains without activation or spurious retries."""
    spec, _ = schedule(tmp_path)
    assert spec.policy is not None
    disabled = spec.policy.model_copy(update={"mode": "disabled"})
    spec = spec.model_copy(update={"policy": disabled})
    worker = Scheduler(tmp_path)
    worker.register(spec)
    outcome = worker.tick(spec.starts_at)
    assert outcome[0]["state"] == "succeeded"
    assert _mapping(_mapping(outcome[0]["release"])["decision"])["reason"] == "policy_disabled"
    assert ReleaseRegistry(tmp_path / "control.sqlite").active(spec.model.model_id) is None


def test_restart_recovers_abandoned_preparation_attempt(tmp_path: Path) -> None:
    """Restart recovers abandoned preparation attempt."""
    spec, _ = schedule(tmp_path)
    worker = Scheduler(tmp_path)
    worker.register(spec)
    worker._plan(spec.starts_at)
    key = worker.status()["occurrences"][0]["occurrence_id"]
    with worker.journal._connect() as conn:
        conn.execute(
            "UPDATE occurrences SET state='running',attempts=1 WHERE occurrence_id=?", [key]
        )
        conn.execute(
            "INSERT INTO occurrence_attempts (occurrence_id,attempt,started_at,state) "
            "VALUES (?,1,?,'running')",
            [key, spec.starts_at.isoformat()],
        )
    later = datetime.now(UTC) + timedelta(hours=2)  # past the swept attempt's backoff (F9)
    restarted = Scheduler(tmp_path)
    assert restarted.tick(spec.starts_at) == []
    outcome = Scheduler(tmp_path, clock=lambda: later).tick(spec.starts_at)
    assert outcome[0]["state"] == "succeeded"
    history = worker.status()["attempts"]
    assert history[0]["error"] == "abandoned worker"
    assert history[1]["state"] == "succeeded"


@pytest.mark.parametrize("signal_callback", [False, True])
def test_cooperative_stop_finishes_current_model_before_next_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signal_callback: bool
) -> None:
    """A stop request (flag or callback) lets the running model finish, then skips the next job."""
    spec, _ = schedule(tmp_path)
    other_model = spec.model.model_copy(
        update={"model_id": "other-model", "promotion_policy_ref": "other-model-accuracy-v1"}
    )
    other = spec.model_copy(
        update={
            "schedule_id": "other-schedule",
            "model": other_model,
            "policy": public_policy(other_model, min_events=20),
        }
    )
    worker = Scheduler(tmp_path)
    worker.register(spec)
    worker.register(other)
    original = worker.checkpoint
    stopped = False

    def stop_after_current(key: str, stage: str, snapshot_id: str | None = None) -> None:
        """Checkpoint as usual, then request a stop once the first model is activated."""
        nonlocal stopped
        original(key, stage, snapshot_id)
        if stage == "activation_recorded":
            stopped = True
            if not signal_callback:
                worker.running(False)

    monkeypatch.setattr(worker, "checkpoint", stop_after_current)
    worker.running(True)
    result = worker.tick(
        spec.starts_at,
        stop_when_disabled=True,
        stop_requested=(lambda: stopped) if signal_callback else None,
    )
    assert len(result) == 1 and result[0]["state"] == "succeeded"
    assert sorted(str(row["state"]) for row in worker.status()["occurrences"]) == [
        "pending",
        "succeeded",
    ]


def test_delayed_first_activation_alerts_once_when_reference_changes(tmp_path: Path) -> None:
    """A later replay window may change the fitted median before any incumbent exists."""
    spec, _ = schedule(tmp_path)
    notices: list[RetrainingNotice] = []

    class Recorder:
        """Keep final alerts for independent verification."""

        def notify(self, notice: RetrainingNotice) -> None:
            """Record one delivered notice."""
            notices.append(notice)

    clock = FakeClock()
    worker = Scheduler(tmp_path, clock=clock, notifier=Recorder())
    worker.register(spec)
    delayed = spec.starts_at + timedelta(days=3)
    [outcome] = worker.tick(delayed)
    assert outcome["state"] == "alert" and outcome["code"] == "job_failed"
    [notice] = notices
    assert notice.final and notice.next_attempt_at is None and notice.event == "failed"
    assert notice.run_id == outcome["occurrence_id"]
    assert "Frozen baseline" in notice.message and "freeze-reference" in notice.message
    assert notice.message == outcome["error"]
    assert (
        spec.model.baseline_artifact_ref and spec.model.baseline_artifact_ref not in notice.message
    )
    clock.advance(7200)
    restarted = Scheduler(tmp_path, clock=clock, notifier=Recorder())
    assert restarted.tick(delayed) == []
    status = restarted.status()
    occurrence = status["occurrences"][-1]
    assert occurrence["state"] == "alert" and occurrence["attempts"] == 1
    assert occurrence["next_attempt_at"] is None and occurrence["error"] == notice.message
    [attempt] = status["attempts"]
    assert attempt["state"] == "alert" and len(notices) == 1
    assert spec.policy and notice.run_id
    with pytest.raises(ValueError, match="Frozen baseline"):
        promote_run(tmp_path, spec.model, spec.policy, notice.run_id)
    with sqlite3.connect(tmp_path / "control.sqlite") as db:
        assert db.execute("SELECT count(*) FROM active_models").fetchone() == (0,)
        assert db.execute("SELECT count(*) FROM release_events").fetchone() == (0,)


def test_rollback_preserves_reserved_requirement(tmp_path: Path) -> None:
    snapshot, model, _ = setup(tmp_path, "random-forest-regressor")
    weak = weak_model(model)
    policy = public_policy(weak, min_events=20)
    strong = weak.model_copy(
        update={"algorithm": public_model(weak.dataset, "ridge").algorithm, "lifecycle": "active"}
    )
    run_tabular(tmp_path, weak, snapshot, "weak", policy)
    assert promote_run(tmp_path, weak, policy, "weak").activated
    run_tabular(tmp_path, strong, snapshot, "strong", policy)
    current = promote_run(tmp_path, strong, policy, "strong")
    assert current.activated and current.holdout
    with pytest.raises(ValueError, match="reserved"):
        rollback(tmp_path, strong.model_id, "restore")
    assert ReleaseRegistry(tmp_path / "control.sqlite").active(model.model_id) == current.active


def test_schedule_reports_blocked_reserved_cohort(tmp_path: Path) -> None:
    spec, _ = schedule(tmp_path)
    assert spec.policy
    spec = spec.model_copy(
        update={
            "model": spec.model.model_copy(update={"lifecycle": "active"}),
            "policy": spec.policy.model_copy(update={"minimum_rows": 25}),
        }
    )
    worker = Scheduler(tmp_path)
    worker.register(spec)
    [row] = worker.tick(spec.starts_at)
    assert row["state"] == "failed" and "insufficient_rows" in str(row["error"])
    assert ReleaseRegistry(tmp_path / "control.sqlite").active(spec.model.model_id) is None


@pytest.mark.parametrize("persistent", [True, False])
def test_second_receiver_loses_ack(tmp_path: Path, persistent: bool) -> None:
    """A lost reply replays the same notice, even at the last retry boundary."""
    from contextlib import closing

    from ml_delivery.notifiers import FanoutNotifier
    from ml_delivery.scheduling import MAX_NOTICE_ATTEMPTS

    clock = FakeClock()
    target = tmp_path / "receivers.sqlite"
    with closing(sqlite3.connect(target)) as db, db:
        db.execute("CREATE TABLE effects(receiver,id,payload,PRIMARY KEY(receiver,id))")
        db.execute("CREATE TABLE calls(receiver,id,payload)")

    class Receiver:
        def __init__(self, receiver: int) -> None:
            self.receiver = receiver

        def notify(self, notice: RetrainingNotice) -> None:
            assert notice.notice_id
            with closing(sqlite3.connect(target)) as db, db:
                fields = (self.receiver, notice.notice_id, notice.model_dump_json())
                db.execute("INSERT INTO calls VALUES(?,?,?)", fields)
                db.execute("INSERT OR IGNORE INTO effects VALUES(?,?,?)", fields)
                delivered = db.execute(
                    "SELECT count(*) FROM calls WHERE receiver=? AND id=?", fields[:2]
                ).fetchone()[0]
            if self.receiver == 2 and (persistent or delivered == 1):
                raise OSError("PRIVATE receiver detail")

    def restart() -> Scheduler:
        return Scheduler(tmp_path, clock=clock, notifier=FanoutNotifier([Receiver(1), Receiver(2)]))

    first = restart()
    key = "durable"
    notice = RetrainingNotice(event="completed", job_id="batch", message="ready")
    expected = notice.model_copy(update={"notice_id": key}).model_dump_json()
    assert first.notify(notice, key)
    attempts = MAX_NOTICE_ATTEMPTS if persistent else 2
    for number in range(1, attempts):
        retry = restart()
        status = retry.status()["notices"]
        assert status["pending"] == 1 and not status["dead"] and not status["sent"]
        assert "PRIVATE" not in repr(status) and "receiver 2 failed" in repr(status)
        with retry.journal._connect() as db:
            assert db.execute("SELECT notice_id,payload,attempts FROM notices").fetchall() == [
                (key, expected, number)
            ]
        clock.advance(min(3600, 30 * 2 ** (number - 1)) - 1)
        assert retry.deliver_notices() == {}
        clock.advance(1)
        assert retry.deliver_notices(limit=0) == {}
        assert bool(retry.deliver_notices(limit=1)) == persistent
    clock.advance(86400)
    final = restart()
    assert final.deliver_notices() == {} and final.notify(notice, key) is None
    status = final.status()["notices"]
    assert status["pending"] == 0 and status["dead"] == int(persistent)
    assert status["sent"] == int(not persistent)
    with final.journal._connect() as db:
        assert db.execute(
            "SELECT notice_id,payload,attempts,next_attempt_at,claimed_until FROM notices"
        ).fetchall() == [(key, expected, attempts, None, None)]
    with closing(sqlite3.connect(target)) as db:
        assert db.execute("SELECT * FROM effects ORDER BY receiver").fetchall() == [
            (1, key, expected),
            (2, key, expected),
        ]
        assert db.execute(
            "SELECT receiver,id,payload,count(*) FROM calls "
            "GROUP BY receiver,id,payload ORDER BY receiver"
        ).fetchall() == [(1, key, expected, attempts), (2, key, expected, attempts)]


def test_negative_notice_limit_cannot_dispatch_all_pending(tmp_path: Path) -> None:
    from unittest.mock import Mock

    receiver = Mock()
    worker = Scheduler(tmp_path, notifier=receiver)
    with worker.journal._connect() as db:
        for key in ("a", "b"):
            worker._record_notice(
                db,
                RetrainingNotice(event="completed", job_id="demo", message=key),
                key,
                queue=False,
            )
    with pytest.raises(ValueError, match="limit"):
        worker.deliver_notices(-1)
    assert not receiver.mock_calls and worker.status()["notices"]["pending"] == 2
    assert worker.deliver_notices(1) == {} and worker.status()["notices"]["pending"] == 1
    assert receiver.notify.call_count == 1


def test_notice_payload_cannot_substitute_another_receiver_id(tmp_path: Path) -> None:
    """Read errors do not claim or publish a misidentified message."""
    from unittest.mock import Mock

    receiver = Mock()
    worker = Scheduler(tmp_path, notifier=receiver)
    with worker.journal._connect() as db:
        worker._record_notice(
            db,
            RetrainingNotice(event="completed", job_id="demo", message="ready"),
            "one",
            queue=False,
        )
        db.execute("UPDATE notices SET payload=json_set(payload,'$.notice_id','two')")
        before = db.execute("SELECT * FROM notices").fetchone()
    with pytest.raises(ValueError, match="notice identity"):
        worker.deliver_notices()
    with worker.journal._connect() as db:
        assert db.execute("SELECT * FROM notices").fetchone() == before
    assert not receiver.mock_calls
