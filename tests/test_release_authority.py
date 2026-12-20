"""Two opposite synthetic populations exercise real reserved decisions and restoration."""

import sqlite3
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import patch

import joblib
import pytest
from ml_adapters import authority as a
from ml_adapters.control import RunJournal
from ml_adapters.registry import ReleaseReceipt, ReleaseRegistry
from ml_contracts import ModelContract, PromotionPolicy
from ml_delivery.demo import demo_model, demo_policy, synthetic_dataset
from ml_delivery.public_data import freeze_public
from ml_delivery.releases import freeze_reference, promote_run, proposed_change, rollback
from ml_delivery.runner import run_experiment
from ml_delivery.serving import score_active

READER = "local-review"
NOW = datetime(2026, 1, 1, tzinfo=UTC)
END = NOW + timedelta(days=1)


def prepare(root: Path, *, flip: bool = False) -> tuple[ModelContract, PromotionPolicy]:
    spec, _ = synthetic_dataset(300)
    model = demo_model(spec)
    policy = demo_policy(10).model_copy(update={"bootstrap_resamples": 200})
    for i, run in enumerate(("first", "next")):
        _, frame = synthetic_dataset(300, seed=7 + i)
        frame["account_id"] += 10000 * i
        frame["observed_at"] += timedelta(days=i)
        frame["renewed"] = (frame["usage"] * (1 - 2 * i) > 0).astype("int64")
        if flip and i:
            from ml_framework.data import split_dataset

            held = split_dataset(frame, spec).test
            mask = frame.account_id.isin(held.account_id)
            frame.loc[mask, "renewed"] = 1 - frame.loc[mask, "renewed"]
        snap = freeze_public(root, spec, frame, {"version": i}, NOW)["csv_snapshot"]
        if i == 0:
            run_experiment(root, model, policy, snap, "draft")
            model = freeze_reference(root, model, policy, "draft").model_copy(
                update={"lifecycle": "active"}
            )
        run_experiment(root, model, policy, snap, run)
    a.enroll(root, model.model_id)
    return model, policy


def saved(root: Path) -> list[str]:
    with ReleaseRegistry(root / "control.sqlite").journal._connect() as db:
        return list(db.iterdump())


def check(root: Path, model: str, generation: int, claims: int) -> str:
    registry = ReleaseRegistry(root / "control.sqlite")
    active = registry.active(model)
    assert active and active.generation == generation
    release = registry.authorized_release(model, active.release_id)
    assert release.model.lifecycle == "active"
    with registry.journal._connect() as db:
        assert db.execute("SELECT count(*) FROM active_models").fetchone() == (1,)
        assert db.execute("SELECT count(*) FROM reserved_claims").fetchone() == (claims,)
        assert db.execute(
            "SELECT count(*) FROM release_events WHERE json_extract(payload,'$.activated')=1"
        ).fetchone() == (generation,)
        assert (
            db.execute("SELECT count(*) FROM release_approvals WHERE state='spent'").fetchone()
            == db.execute("SELECT count(*) FROM release_events").fetchone()
        )
    return active.release_id


def test_bound_decision(tmp_path: Path) -> None:
    model, policy = prepare(tmp_path)
    key = model.model_id
    with patch.object(a, "_now", return_value=NOW):
        change = proposed_change(tmp_path, model, "first", "first")
        a.approve(tmp_path, change, READER, END)
        before = saved(tmp_path)
        with patch.object(joblib, "load", side_effect=AssertionError):
            for reader in (None, "wrong"):
                with pytest.raises(ValueError):
                    promote_run(tmp_path, model, policy, "first", reviewer=reader)
            with pytest.raises(ValueError):
                promote_run(tmp_path, model, policy, "next", "first", reviewer=READER)
            with pytest.raises(ValueError):
                promote_run(
                    tmp_path,
                    model.model_copy(update={"model_version": "2.0.0"}),
                    policy,
                    "first",
                    reviewer=READER,
                )
            with pytest.raises(ValueError):
                promote_run(
                    tmp_path,
                    model,
                    policy.model_copy(update={"bootstrap_resamples": 201}),
                    "first",
                    reviewer=READER,
                )
            with (
                patch("ml_delivery.releases.runtime_digest", return_value="a" * 64),
                pytest.raises(ValueError),
            ):
                promote_run(tmp_path, model, policy, "first", reviewer=READER)
            with patch.object(a, "_now", return_value=END), pytest.raises(ValueError):
                promote_run(tmp_path, model, policy, "first", reviewer=READER)
        assert before == saved(tmp_path)
        result = promote_run(tmp_path, model, policy, "first", reviewer=READER)
        assert result.activated and result.holdout and result.holdout.rows == 60
        check(tmp_path, key, 1, 60)
        registry = ReleaseRegistry(tmp_path / "control.sqlite")
        with registry.journal._connect() as db:
            db.execute("DELETE FROM active_models")
        with pytest.raises(ValueError, match="generation"):
            registry.active(key)
        with pytest.raises(ValueError, match="generation"):
            proposed_change(tmp_path, model, "again", "next")


def test_revocation_order_and_loss(tmp_path: Path) -> None:
    model, policy = prepare(tmp_path, flip=True)
    key = model.model_id
    ready = Event()
    resume = Event()
    original = a.check

    def delay(
        db: sqlite3.Connection, change: a.Change, reviewer: str | None, *, spend: bool = False
    ) -> None:
        original(db, change, reviewer, spend=spend)
        if not spend:
            ready.set()
            assert resume.wait(15)

    with patch.object(a, "_now", return_value=NOW):
        a.approve(tmp_path, proposed_change(tmp_path, model, "race", "first"), READER, END)
        with ThreadPoolExecutor(1) as pool, patch.object(a, "check", delay):
            task = pool.submit(
                promote_run, tmp_path, model, policy, "first", "race", reviewer=READER
            )
            try:
                assert ready.wait(15)
                a.revoke(tmp_path, "race")
            finally:
                resume.set()
            with pytest.raises(ValueError, match="withheld"):
                task.result(timeout=15)
        assert ReleaseRegistry(tmp_path / "control.sqlite").active(key) is None
        for op in ("first", "next"):
            a.approve(tmp_path, proposed_change(tmp_path, model, op, op), READER, END)
            decision = promote_run(tmp_path, model, policy, op, reviewer=READER)
            with pytest.raises(ValueError, match="spent"):
                a.revoke(tmp_path, op)
            assert decision.activated == (op == "first") and decision.holdout
        check(tmp_path, key, 1, 120)


def test_faults_and_restoration(tmp_path: Path) -> None:
    model, policy = prepare(tmp_path)
    key = model.model_id
    registry = ReleaseRegistry(tmp_path / "control.sqlite")

    connect = RunJournal._connect
    interrupt = True

    @contextmanager
    def fail(journal: RunJournal, timeout: float = 10) -> Iterator[sqlite3.Connection]:
        with connect(journal, timeout) as db:
            yield db
            changed = (
                db.total_changes > 0
                and db.execute(
                    "SELECT 1 FROM release_events WHERE operation_id=?", (op,)
                ).fetchone()
            )
            if changed and interrupt:
                raise OSError("before commit")
        if changed:
            raise OSError("lost reply")

    def perform(op: str) -> ReleaseReceipt:
        if op == "back":
            return rollback(tmp_path, key, op, reviewer=READER)
        return promote_run(tmp_path, model, policy, op, reviewer=READER)

    with patch.object(a, "_now", return_value=NOW):
        a.approve(tmp_path, proposed_change(tmp_path, model, "first", "first"), READER, END)
        perform("first")
        first = check(tmp_path, key, 1, 60)
        stale = proposed_change(tmp_path, model, "stale", "next")
        a.approve(tmp_path, stale, READER, END)
        for generation, op in enumerate(("next", "back"), 1):
            change = proposed_change(tmp_path, model, op, op if op == "next" else None)
            a.approve(tmp_path, change, READER, END)
            if op == "back":
                with (
                    patch.object(joblib, "load", side_effect=AssertionError),
                    pytest.raises(ValueError),
                ):
                    rollback(tmp_path, key, op)
                previous = registry.active(key)
                assert previous is not None
                direct = ReleaseReceipt(
                    operation_id=op,
                    action="rollback",
                    activated=True,
                    active=previous.model_copy(
                        update={
                            "generation": 3,
                            "release_id": first,
                            "predecessor_id": previous.release_id,
                        }
                    ),
                    candidate=None,
                    decision=None,
                    reference_evaluation=None,
                )
                with pytest.raises(ValueError, match="requires approval"):
                    registry.apply(direct, "binding", previous)
            writes = [
                "UPDATE ON release_approvals",
                "UPDATE ON active_models",
                "INSERT ON release_events",
            ]
            if op == "next":
                writes += ["INSERT ON releases"] + [
                    f"INSERT ON reserved_claims WHEN (SELECT count(*) FROM reserved_claims)={n}"
                    for n in (61, 90, 120)
                ]
            before = saved(tmp_path)
            for boundary in writes:
                with registry.journal._connect() as db:
                    db.execute(
                        f"CREATE TRIGGER stop AFTER {boundary} "
                        "BEGIN SELECT RAISE(ABORT,'stop'); END"
                    )
                with pytest.raises((sqlite3.IntegrityError, ValueError)):
                    perform(op)
                with registry.journal._connect() as db:
                    db.execute("DROP TRIGGER stop")
                assert saved(tmp_path) == before
                check(tmp_path, key, generation, generation * 60)

            interrupt = True
            with patch.object(RunJournal, "_connect", fail):
                with pytest.raises(OSError, match="before commit"):
                    perform(op)
                assert saved(tmp_path) == before
                interrupt = False
                with pytest.raises(OSError, match="lost reply"):
                    perform(op)
            active = check(tmp_path, key, generation + 1, 120)
            assert (active == first) == (op == "back")
            after = saved(tmp_path)
            with patch.object(a, "_now", return_value=END):
                receipt = perform(op)
                assert (
                    receipt == perform(op)
                    and receipt.active
                    and receipt.active.release_id == active
                )
            assert saved(tmp_path) == after
        assert previous is not None
        with registry.journal._connect() as db:
            db.execute(
                "UPDATE active_models SET generation=2,release_id=?,predecessor_id=?",
                (previous.release_id, first),
            )
        with pytest.raises(ValueError, match="generation"):
            score_active(tmp_path, key, stale.snapshot_id, "stale-batch")
        with registry.journal._connect() as db:
            assert not db.execute("SELECT * FROM scoring_pins").fetchall()
            db.execute("UPDATE active_models SET release_id=?", (first,))
        with registry.journal._connect() as db:
            assert previous is not None
            db.execute("UPDATE active_models SET generation=1,predecessor_id=NULL")
        with pytest.raises(ValueError, match="generation"):
            registry.active(key)
        with registry.journal._connect() as db:
            db.execute(
                "UPDATE active_models SET generation=3,predecessor_id=?", (previous.release_id,)
            )
        with pytest.raises(ValueError, match="withheld"):
            promote_run(tmp_path, model, policy, "next", "stale", reviewer=READER)
        batch = (tmp_path, key, stale.snapshot_id, "pending")
        with patch.object(RunJournal, "begin", side_effect=OSError), pytest.raises(OSError):
            score_active(*batch)
        with registry.journal._connect() as db:
            db.execute("UPDATE scoring_pins SET active_json=json_set(active_json,'$.generation',9)")
        with pytest.raises(ValueError):
            score_active(*batch)
        with registry.journal._connect() as db:
            db.execute("UPDATE scoring_pins SET active_json=json_set(active_json,'$.generation',3)")
        a.approve(tmp_path, proposed_change(tmp_path, model, "again"), READER, END)
        with registry.journal._connect() as db:
            db.execute("DELETE FROM release_approvals WHERE operation='back'")
        with pytest.raises(ValueError, match="Missing original"):
            rollback(tmp_path, key, "again", reviewer=READER)
        with pytest.raises(ValueError, match="Missing original"):
            score_active(*batch)


def test_regression_and_changed_pins(tmp_path: Path) -> None:
    from ml_delivery.models import public_model, public_policy
    from ml_delivery.tabular_runner import run_tabular

    spec, frame = synthetic_dataset(300)
    frame["renewed"] = (frame.usage * 30).astype(int)
    snap = freeze_public(tmp_path, spec, frame, {}, NOW)["csv_snapshot"]
    draft = public_model(spec, "ridge")
    policy = public_policy(draft, min_events=10)
    run_tabular(tmp_path, draft, snap, "draft", policy)
    model = freeze_reference(tmp_path, draft, policy, "draft").model_copy(
        update={"lifecycle": "active"}
    )
    run_tabular(tmp_path, model, snap, "fit", policy)
    key = model.model_id
    with pytest.raises(ValueError):
        proposed_change(tmp_path, model, "fit", "fit")
    a.enroll(tmp_path, key)
    with patch.object(a, "_now", return_value=NOW):
        with pytest.raises(ValueError):
            proposed_change(tmp_path, draft, "draft", "draft")
        change = proposed_change(tmp_path, model, "fit", "fit")
        for field in ("policy", "model", "runtime", "snapshot", "artifact", "result", "binding"):
            altered = change.model_copy(update={field: "0" * 64, "operation": field})
            a.approve(tmp_path, altered, READER, END)
            with (
                patch.object(joblib, "load", side_effect=AssertionError),
                pytest.raises(ValueError, match="withheld"),
            ):
                promote_run(tmp_path, model, policy, "fit", field, reviewer=READER)
        a.approve(tmp_path, change, READER, END)
        with (
            patch.object(a, "_now", side_effect=[NOW, END]),
            pytest.raises(ValueError, match="withheld"),
        ):
            promote_run(tmp_path, model, policy, "fit", reviewer=READER)
        assert ReleaseRegistry(tmp_path / "control.sqlite").active(key) is None
        assert promote_run(tmp_path, model, policy, "fit", reviewer=READER).activated
        check(tmp_path, key, 1, 60)


def test_recheck_target_and_current_runtime(tmp_path: Path) -> None:
    from ml_adapters import SnapshotStore
    from ml_delivery.releases import completed_run
    from ml_delivery.runner import runtime_digest

    model, policy = prepare(tmp_path)
    key = model.model_id
    registry = ReleaseRegistry(tmp_path / "control.sqlite")
    original = ReleaseRegistry._commit
    runtime = runtime_digest()
    changed = False

    def current_runtime() -> str:
        return "0" * 64 if changed else runtime

    def drift(*args: Any, **kwargs: Any) -> ReleaseReceipt:
        nonlocal changed
        changed = True
        return original(*args, **kwargs)

    with patch.object(a, "_now", return_value=NOW):
        for run in ("first", "next"):
            a.approve(tmp_path, proposed_change(tmp_path, model, run, run), READER, END)
            with (
                patch.object(SnapshotStore, "load", side_effect=AssertionError),
                pytest.raises(ValueError),
            ):
                promote_run(tmp_path, model, policy, run, reviewer="other")
            with (
                patch(
                    "ml_delivery.releases.runtime_digest",
                    side_effect=current_runtime,
                ),
                patch.object(ReleaseRegistry, "_commit", drift),
                pytest.raises(ValueError),
            ):
                promote_run(tmp_path, model, policy, run, reviewer=READER)
            changed = False
            promote_run(tmp_path, model, policy, run, reviewer=READER)
        a.approve(tmp_path, proposed_change(tmp_path, model, "back"), READER, END)
        with (
            patch(
                "ml_delivery.releases.runtime_digest",
                side_effect=current_runtime,
            ),
            patch.object(ReleaseRegistry, "_commit", drift),
            pytest.raises(ValueError),
        ):
            rollback(tmp_path, key, "back", reviewer=READER)
        current = registry.active(key)
        assert current and current.predecessor_id
        with registry.journal._connect() as db:
            record = db.execute(
                "SELECT * FROM release_approvals WHERE operation='first'"
            ).fetchone()
            db.execute("DELETE FROM release_approvals WHERE operation='first'")
        with pytest.raises(ValueError):
            registry.authorized_release(key, current.predecessor_id)
        with pytest.raises(ValueError):
            rollback(tmp_path, key, "back", reviewer=READER)
        with registry.journal._connect() as db:
            db.execute("INSERT INTO release_approvals VALUES(?,?,?,?,?)", record)
        data = (
            tmp_path
            / "snapshots"
            / completed_run(tmp_path, "first").snapshot.snapshot_id
            / "data.parquet"
        )
        data.write_bytes(b"broken")
        with patch.object(joblib, "load", side_effect=AssertionError), pytest.raises(ValueError):
            rollback(tmp_path, key, "back", reviewer=READER)
        check(tmp_path, key, 2, 120)
        a.revoke(tmp_path, "back")
        with registry.journal._connect() as db:
            db.execute("DELETE FROM release_enrollment")
        with pytest.raises(ValueError, match="Incomplete"):
            rollback(tmp_path, key, "back")


def test_enrolled_forecast_is_unsupported(tmp_path: Path) -> None:
    from ml_delivery.forecast_demo import forecast_model, synthetic_panel

    draft = forecast_model(synthetic_panel(2, 1032)[0])
    model = ModelContract.model_validate(
        {**draft.model_dump(), "lifecycle": "active", "baseline_artifact_ref": "sha256:" + "b" * 64}
    )
    model.activation_baseline()
    a.enroll(tmp_path, model.model_id)
    with pytest.raises(ValueError, match="tabular"):
        proposed_change(tmp_path, model, "comparison", "run")


def test_enrolled_transition_trace(tmp_path: Path) -> None:
    """No draft or stale lease may spend authority, including on a replay."""
    from ml_adapters.control import LeaseFence, StaleLeaseError

    model, policy = prepare(tmp_path)
    key = model.model_id
    registry = ReleaseRegistry(tmp_path / "control.sqlite")
    expired = LeaseFence("abandoned", 1)
    with patch.object(a, "_now", return_value=NOW):
        with registry.journal._connect() as db:
            assert a.enrolled(db, key)
        assert registry.active(key) is None
        state = saved(tmp_path)
        with pytest.raises(ValueError):
            promote_run(
                tmp_path,
                model.model_copy(update={"lifecycle": "draft"}),
                policy,
                "draft",
                reviewer=READER,
            )
        assert saved(tmp_path) == state
        releases = []
        for generation, op in enumerate(("first", "next", "restore"), 1):
            candidate = op if op != "restore" else None
            change = proposed_change(tmp_path, model, op, candidate)
            a.approve(tmp_path, change, READER, END)

            def attempt(
                fence: LeaseFence | None, candidate: str | None = candidate, op: str = op
            ) -> ReleaseReceipt:
                if candidate is None:
                    return rollback(tmp_path, key, op, reviewer=READER, fence=fence)
                return promote_run(
                    tmp_path, model, policy, candidate, op, reviewer=READER, fence=fence
                )

            state = saved(tmp_path)
            with pytest.raises(StaleLeaseError):
                attempt(expired)
            # Simulate a lease lost after optimistic review but before registry apply.
            with patch.object(ReleaseRegistry, "check_fence"), pytest.raises(StaleLeaseError):
                attempt(expired)
            assert saved(tmp_path) == state
            if candidate is None:
                with registry.journal._connect() as db:
                    db.execute(
                        "CREATE TRIGGER fault AFTER INSERT ON release_events BEGIN "
                        "INSERT INTO reserved_claims VALUES('extra','restore','other'); END"
                    )
                with pytest.raises(ValueError, match="reserved"):
                    attempt(None)
                with registry.journal._connect() as db:
                    db.execute("DROP TRIGGER fault")
                assert saved(tmp_path) == state
            receipt = attempt(None)
            state = saved(tmp_path)
            assert receipt == attempt(None)
            with pytest.raises(StaleLeaseError):
                attempt(expired)
            assert saved(tmp_path) == state
            release = check(tmp_path, key, generation, min(generation, 2) * 60)
            assert receipt.active and receipt.active.release_id == release
            with registry.journal._connect() as db:
                assert a.spent(db, key, op) == change
            releases.append(release)
        assert releases[0] == releases[2] != releases[1]


def test_commit_reconciles_operation_and_reserved_keys(tmp_path: Path) -> None:
    """Faults at the last insert cannot spend permission without its exact receipt."""
    model, policy = prepare(tmp_path)
    key = model.model_id
    registry = ReleaseRegistry(tmp_path / "control.sqlite")
    with patch.object(a, "_now", return_value=NOW):
        change = proposed_change(tmp_path, model, "submit", "first")
        a.approve(tmp_path, change, READER, END)

        def submit() -> ReleaseReceipt:
            return promote_run(tmp_path, model, policy, "first", "submit", reviewer=READER)

        before = saved(tmp_path)
        for write in (
            "DELETE FROM active_models",
            "UPDATE active_models SET predecessor_id='wrong'",
            "DELETE FROM release_approvals",
            "UPDATE releases SET payload='{}'",
            "UPDATE releases SET model_id='wrong'",
            "UPDATE releases SET artifact='wrong'",
            "DELETE FROM release_events",
            "UPDATE release_events SET operation_id='another'",
            "UPDATE release_events SET binding='changed'",
            "INSERT INTO reserved_claims VALUES('extra','submit','other')",
            "INSERT INTO reserved_claims SELECT 'extra','another',evidence "
            "FROM reserved_claims LIMIT 1",
        ):
            with registry.journal._connect() as db:
                db.execute(
                    f"CREATE TRIGGER fault AFTER INSERT ON release_events BEGIN {write}; END"
                )
            with pytest.raises(
                ValueError, match="readback|Incomplete reserved|approval|generation|history"
            ):
                submit()
            with registry.journal._connect() as db:
                db.execute("DROP TRIGGER fault")
            assert saved(tmp_path) == before
        receipt = submit()
        identifier = check(tmp_path, key, 1, 60)
        assert (
            receipt.candidate
            == registry.release(identifier)
            == registry.authorized_release(key, identifier)
        )
        with registry.journal._connect() as db:
            assert a.spent(db, key, "submit") == change
            operation, binding, payload = db.execute(
                "SELECT operation_id,binding,payload FROM release_events"
            ).fetchone()
            assert operation == "submit" and payload == receipt.model_dump_json()
            assert db.execute(
                "SELECT operation,evidence,count(*) FROM reserved_claims GROUP BY 1,2"
            ).fetchall() == [("submit", receipt.digest(), 60)]
        after = saved(tmp_path)
        assert registry.receipt(operation, binding) == submit() == receipt
        assert saved(tmp_path) == after
        with registry.journal._connect() as db:
            db.execute("UPDATE release_events SET operation_id='another'")
        with pytest.raises(ValueError):
            registry.receipt("another", binding)
        with pytest.raises(ValueError):
            registry.authorized_release(key, identifier)


@contextmanager
def verify_reviewed_restore(
    root: Path, model: ModelContract, policy: PromotionPolicy, clock: datetime
) -> Iterator[str]:
    """A monitoring finding cannot renew an expired grant or follow an incumbent switch."""
    registry = ReleaseRegistry(root / "control.sqlite")
    key = model.model_id
    first = check(root, key, 1, 60)
    expires = clock + timedelta(hours=1)
    with patch.object(a, "_now", return_value=clock):
        a.approve(
            root, proposed_change(root, model, "old", "next"), READER, expires + timedelta(hours=1)
        )
        a.approve(root, proposed_change(root, model, "next", "next"), READER, expires)
        second = promote_run(root, model, policy, "next", reviewer=READER)
        assert second.activated and second.active
        assert check(root, key, 2, 120) == second.active.release_id != first
        with registry.journal._connect() as db:
            members = db.execute("SELECT * FROM reserved_claims ORDER BY member").fetchall()
        yield second.active.release_id
        a.approve(root, proposed_change(root, model, "expires"), READER, expires)
        pending = saved(root)
        with pytest.raises(ValueError, match="withheld"):
            rollback(root, key, "monitor", reviewer=READER)
        with (
            patch.object(a, "_now", side_effect=[clock, expires]),
            pytest.raises(ValueError, match="withheld"),
        ):
            rollback(root, key, "expires", reviewer=READER)
        assert saved(root) == pending
        assert check(root, key, 2, 120) == second.active.release_id
    with patch.object(a, "_now", return_value=expires):
        for op in ("stale", "restore"):
            a.approve(root, proposed_change(root, model, op), READER, expires + timedelta(hours=1))
        restored = rollback(root, key, "restore", reviewer=READER)
        assert restored.active and restored.active.release_id == first
        state = saved(root)
        with pytest.raises(ValueError, match="withheld"):
            rollback(root, key, "stale", reviewer=READER)
        # The same release is active again, under a different generation.
        with pytest.raises(ValueError, match="withheld"):
            promote_run(root, model, policy, "next", "old", reviewer=READER)
        assert rollback(root, key, "restore", reviewer=READER) == restored
        assert promote_run(root, model, policy, "next", reviewer=READER) == second
        assert saved(root) == state
    assert check(root, key, 3, 120) == first
    with registry.journal._connect() as db:
        assert members == db.execute("SELECT * FROM reserved_claims ORDER BY member").fetchall()
        assert dict(db.execute("SELECT operation,state FROM release_approvals")) == {
            "first": "spent",
            "next": "spent",
            "expires": "approved",
            "stale": "approved",
            "old": "approved",
            "restore": "spent",
        }
