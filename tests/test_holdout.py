"""The reserved panel must independently support each active tabular release."""

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ml_adapters.registry import ReleaseRegistry
from ml_contracts import ModelContract, PromotionPolicy, RetrainingNotice
from ml_delivery.demo import demo_model, demo_policy, synthetic_dataset
from ml_delivery.public_data import freeze_public
from ml_delivery.releases import freeze_reference, promote_run
from ml_delivery.runner import run_experiment
from ml_delivery.scheduling import Scheduler, ScheduleSpec
from ml_framework.data import split_dataset


def _fit(
    root: Path, flip: bool = False, single: bool = False
) -> tuple[ModelContract, PromotionPolicy, str]:
    """Reserve the same 60 observations, optionally reversing only their outcomes."""
    spec, frame = synthetic_dataset(300)
    if flip or single:
        parts = split_dataset(frame, spec)
        test = frame.account_id.isin(parts.test.account_id)
        frame.loc[test, "renewed"] = 0 if single else 1 - frame.loc[test, "renewed"]
        changed = split_dataset(frame, spec)
        assert parts.train.equals(changed.train)
        assert parts.validation.equals(changed.validation)
    snap = freeze_public(root, spec, frame, {}, datetime(2022, 1, 1, tzinfo=UTC))["csv_snapshot"]
    draft = demo_model(spec)
    policy = demo_policy(10).model_copy(update={"bootstrap_resamples": 200})
    run_experiment(root, draft, policy, snap, "draft")
    model = freeze_reference(root, draft, policy, "draft").model_copy(
        update={"lifecycle": "active"}
    )
    result = run_experiment(root, model, policy, snap, "fit")
    assert result.decision.status == "eligible"
    return model, policy, snap


def test_reserved_loss_holds_pointer_and_consumes_panel(tmp_path: Path) -> None:
    model, policy, snap = _fit(tmp_path, flip=True)
    receipt = promote_run(tmp_path, model, policy, "fit")
    assert not receipt.activated and receipt.active is None
    assert receipt.holdout and receipt.holdout.decision.reason == "no_improvement"
    assert receipt.holdout.rows == 60
    assert promote_run(tmp_path, model, policy, "fit") == receipt
    run_experiment(tmp_path, model, policy, snap, "alias")
    with pytest.raises(ValueError, match="already consumed"):
        promote_run(tmp_path, model, policy, "alias")
    development = model.model_copy(update={"lifecycle": "development"})
    run_experiment(tmp_path, development, policy, snap, "retry")
    with pytest.raises(ValueError, match="requires an active"):
        promote_run(tmp_path, development, policy, "retry")
    assert ReleaseRegistry(tmp_path / "control.sqlite").active(model.model_id) is None


@settings(deadline=None, max_examples=4)
@given(st.lists(st.booleans(), min_size=1, max_size=3))
def test_crash_and_retry_are_atomic(failures: list[bool]) -> None:
    with TemporaryDirectory() as folder:
        root = Path(folder)
        model, policy, _ = _fit(root)
        db = root / "control.sqlite"
        registry = ReleaseRegistry(db)
        first = None
        for crash in [*failures, False]:
            with sqlite3.connect(db) as conn:
                conn.execute("DROP TRIGGER IF EXISTS interrupt")
                if crash:
                    conn.execute(
                        "CREATE TRIGGER interrupt BEFORE INSERT ON release_events "
                        "BEGIN SELECT RAISE(ABORT,'crash'); END"
                    )
            if crash and first is None:
                with pytest.raises(sqlite3.IntegrityError):
                    promote_run(root, model, policy, "fit")
                assert registry.active(model.model_id) is None
                continue
            receipt = promote_run(root, model, policy, "fit")
            assert receipt.activated and receipt.active and receipt.active.generation == 1
            assert receipt.holdout and receipt.holdout.decision.status == "eligible"
            assert registry.active(model.model_id) == receipt.active
            first = first or receipt
            assert first == receipt
        with sqlite3.connect(db) as conn:
            assert conn.execute("SELECT count(*) FROM reserved_claims").fetchone() == (60,)


def test_regression_checks_readback_of_reserved_claims(tmp_path: Path) -> None:
    from ml_delivery.models import public_model, public_policy
    from ml_delivery.tabular_runner import run_tabular

    spec, frame = synthetic_dataset(300)
    frame["renewed"] = (frame["usage"] * 30).astype(int)
    snap = freeze_public(tmp_path, spec, frame, {}, datetime(2022, 1, 1, tzinfo=UTC))[
        "csv_snapshot"
    ]
    draft = public_model(spec, "ridge")
    policy = public_policy(draft, min_events=10)
    run_tabular(tmp_path, draft, snap, "draft", policy)
    model = freeze_reference(tmp_path, draft, policy, "draft").model_copy(
        update={"lifecycle": "active"}
    )
    run_tabular(tmp_path, model, snap, "fit", policy)
    receipt = promote_run(tmp_path, model, policy, "fit")
    assert receipt.activated and receipt.holdout and receipt.active
    assert receipt.holdout.decision.status == "eligible"
    db = tmp_path / "control.sqlite"
    registry = ReleaseRegistry(db)
    assert (
        registry.authorized_release(model.model_id, receipt.active.release_id) == receipt.candidate
    )
    with sqlite3.connect(db) as conn:
        conn.execute("DELETE FROM reserved_claims WHERE rowid=1")
    with pytest.raises(ValueError, match="reserved"):
        registry.authorized_release(model.model_id, receipt.active.release_id)
    with pytest.raises(ValueError, match="reserved"):
        promote_run(tmp_path, model, policy, "fit")


@pytest.mark.parametrize(
    "fault",
    [
        "DROP TABLE reserved_claims",
        "DELETE FROM reserved_claims WHERE rowid=1",
        "UPDATE release_events SET payload=json_remove(payload,'$.holdout')",
        "DELETE FROM release_events",
    ],
)
def test_incomplete_history_prevents_reuse(tmp_path: Path, fault: str) -> None:
    model, policy, snap = _fit(tmp_path, True)
    assert not promote_run(tmp_path, model, policy, "fit").activated
    with sqlite3.connect(tmp_path / "control.sqlite") as conn:
        conn.execute(fault)
    with pytest.raises(ValueError, match="reserved"):
        promote_run(tmp_path, model, policy, "fit")
    for stage in ("development", "active"):
        trial = model.model_copy(update={"lifecycle": stage})
        run_experiment(tmp_path, trial, policy, snap, stage)
        with pytest.raises(ValueError, match="reserved"):
            promote_run(tmp_path, trial, policy, stage)
    assert ReleaseRegistry(tmp_path / "control.sqlite").active(model.model_id) is None


def test_one_class_consumed_without_fabricating_auc(tmp_path: Path) -> None:
    model, policy, _ = _fit(tmp_path, single=True)
    receipt = promote_run(tmp_path, model, policy, "fit")
    assert receipt.holdout and receipt.holdout.decision.status == "blocked"
    assert receipt.holdout.decision.reason == "only_one_class"
    assert receipt.active is None and not receipt.activated
    assert promote_run(tmp_path, model, policy, "fit") == receipt
    with pytest.raises(ValueError, match="already consumed"):
        promote_run(tmp_path, model, policy, "fit", "second")


@pytest.mark.parametrize(
    ("strategy", "case"),
    [
        ("entity", "returning"),
        ("entity", "same-key"),
        ("entity", "new"),
        ("entity", "other-segment"),
        ("temporal", "returning"),
        ("random", "returning"),
    ],
)
def test_incumbent_training_scope(tmp_path: Path, strategy: str, case: str) -> None:
    """Change observation keys while controlling the full account and segment identity."""
    from ml_framework.data import keys
    from ml_framework.promotion_evidence import entity_keys

    spec, old = synthetic_dataset(300)
    spec = spec.model_copy(
        update={
            "primary_key": ("account_id", "observed_at"),
            "entity_columns": ("account_id", "segment"),
            "split": spec.split.model_copy(update={"strategy": strategy}),
        }
    )
    new = old.copy()
    new["observed_at"] += timedelta(days=1)
    new["account_id"] += 10000
    if case != "new":
        # With seed 42 the sixth row by primary key is in random validation.
        if strategy == "random":
            new.loc[:4, "account_id"] -= 20000
        i = {"entity": 0, "temporal": 180, "random": 5}[strategy]
        new.loc[i, "account_id"] = 101
        new.loc[i, "segment"] = "other" if case == "other-segment" else str(old.loc[101, "segment"])

    if case == "same-key":
        new.loc[0, "observed_at"] = old.observed_at.iloc[101]
    train = split_dataset(old, spec).train
    validation = split_dataset(new, spec).validation
    shared_rows = set(keys(train, spec)).intersection(keys(validation, spec))
    assert len(shared_rows) == int(case == "same-key")
    if case != "new":
        assert 101 in train.account_id.values and 101 in validation.account_id.values
    shared = set(entity_keys(train, spec.entity_columns) or ()).intersection(
        entity_keys(validation, spec.entity_columns) or ()
    )
    assert len(shared) == int(case in ("returning", "same-key"))
    at = datetime(2022, 1, 1, tzinfo=UTC)
    first = freeze_public(tmp_path, spec, old, {"version": 1}, at)["csv_snapshot"]
    second = freeze_public(tmp_path, spec, new, {"version": 2}, at)["csv_snapshot"]
    draft = demo_model(spec)
    policy = demo_policy(10).model_copy(update={"bootstrap_resamples": 200})
    run_experiment(tmp_path, draft, policy, first, "draft")
    model = freeze_reference(tmp_path, draft, policy, "draft").model_copy(
        update={"lifecycle": "active"}
    )
    run_experiment(tmp_path, model, policy, first, "initial")
    prior = promote_run(tmp_path, model, policy, "initial")
    assert prior.active and prior.activated and prior.holdout and prior.holdout.rows == 60
    run_experiment(tmp_path, model, policy, second, "next")
    if strategy == "entity" and shared:
        notices: list[RetrainingNotice] = []

        class Recorder:
            def notify(self, notice: RetrainingNotice) -> None:
                notices.append(notice)

        due = at + timedelta(hours=9)
        worker = Scheduler(tmp_path, clock=lambda: due, notifier=Recorder())
        worker.register(
            ScheduleSpec(
                schedule_id="check",
                model=model,
                policy=policy,
                source_snapshot=second,
                starts_at=due,
                timezone="UTC",
            )
        )
        [alert] = worker.tick()
        assert alert["state"] == "alert" and alert["code"] == "job_failed"
        [notice] = notices
        assert notice.final and notice.next_attempt_at is None
        assert "fresh split" in notice.message and notice.message == alert["error"]
        assert Scheduler(tmp_path, clock=lambda: due + timedelta(hours=1)).tick() == []
        db = tmp_path / "control.sqlite"
        for _ in range(2):
            with pytest.raises(ValueError, match="incumbent training entities"):
                promote_run(tmp_path, model, policy, "next")
            assert ReleaseRegistry(db).active(model.model_id) == prior.active
            assert promote_run(tmp_path, model, policy, "initial") == prior
            with sqlite3.connect(db) as conn:
                assert conn.execute("SELECT count(*) FROM release_events").fetchone() == (1,)
                assert conn.execute("SELECT count(*) FROM reserved_claims").fetchone() == (60,)
    else:
        decision = promote_run(tmp_path, model, policy, "next")
        assert decision.reference_evaluation is not None
