"""Independent reads of simulated evidence, destination and generation after failures."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from ml_contracts.sqlite import connect_sqlite
from ml_contracts.staging import Evidence, Score, batch_digest
from ml_delivery.staging import Rehearsal
from ml_delivery.staging_demo import demo_evidence, demo_rows, rehearse


@pytest.fixture
def evidence() -> dict[str, Evidence]:
    return {run: demo_evidence(run) for run in ("first", "second")}


def open_trial(path: Path, records: dict[str, Evidence]) -> Rehearsal:
    return Rehearsal(
        path,
        tenant="district",
        target="forecast",
        operator="ops",
        reviewer="reviewer",
        resolve=records.__getitem__,
    )


@pytest.fixture
def trial(tmp_path: Path, evidence: dict[str, Evidence]) -> Rehearsal:
    return open_trial(tmp_path, evidence)


def prepare(trial: Rehearsal, evidence: Evidence) -> None:
    trial.stage(evidence, demo_rows(), "first-write")
    trial.stage(evidence, demo_rows()[::-1], "second-write")


def test_canonical_scores() -> None:
    rows = demo_rows()
    assert batch_digest(rows) == batch_digest(rows[::-1])
    row = Score(key="x", as_of=datetime.now(UTC), value="0.200", unit="kw")
    assert row.value == "0.2"
    assert row.digest() == Score(key="x", as_of=row.as_of, value="0.2", unit="kw").digest()
    assert row.digest() != Score(key="x", as_of=row.as_of, value=None, unit="kw").digest()
    with pytest.raises(ValueError):
        Score(key="x", as_of=datetime.now(), value="0", unit="kw")
    with pytest.raises(ValueError):
        Score(key="x", as_of=row.as_of, value="NaN", unit="kw")
    with pytest.raises(ValueError, match="duplicate"):
        batch_digest((row, row))
    with pytest.raises(ValueError):
        batch_digest(())


def test_attempts_are_actual_writes_and_values_are_rechecked(
    trial: Rehearsal, evidence: dict[str, Evidence], tmp_path: Path
) -> None:
    first = evidence["first"]
    receipt = trial.stage(first, demo_rows(), "write")
    assert trial.stage(first, demo_rows(), "write") == receipt
    with pytest.raises(ValueError, match="two"):
        trial.candidate(first.run_id)
    trial.stage(first, demo_rows(), "repeat")
    candidate = trial.candidate(first.run_id)
    with closing(connect_sqlite(tmp_path / "stage.sqlite")) as db, db:
        assert db.execute("SELECT count(*) FROM writes").fetchone()[0] == 2
        assert db.execute("SELECT count(*) FROM scores").fetchone()[0] == len(demo_rows())
        db.execute(
            "UPDATE scores SET payload=? WHERE rowid=1",
            (demo_rows()[0].model_copy(update={"value": "9999"}).model_dump_json(),),
        )
    with pytest.raises(ValueError, match="readback"):
        trial.approve(candidate, "reviewer", datetime.now(UTC) + timedelta(hours=1))


@pytest.mark.parametrize("committed", [True, False])
def test_lost_ack_or_crash_reconciles_one_batch(
    trial: Rehearsal,
    evidence: dict[str, Evidence],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    committed: bool,
) -> None:
    original = trial.destination.write

    def fail(*args: object, **kwargs: object) -> None:
        if committed:
            original(evidence["first"], demo_rows(), "first-write")
        raise TimeoutError

    monkeypatch.setattr(trial.destination, "write", fail)
    with pytest.raises(TimeoutError):
        trial.stage(evidence["first"], demo_rows(), "first-write")
    restart = open_trial(tmp_path, evidence)
    with pytest.raises(ValueError, match="reconcile"):
        restart.stage(evidence["first"], demo_rows(), "another")
    restart.stage(evidence["first"], demo_rows(), "first-write")
    with closing(connect_sqlite(tmp_path / "stage.sqlite", read_only=True)) as db:
        assert db.execute("SELECT count(*) FROM writes").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM scores").fetchone()[0] == len(demo_rows())


def test_offline_destination_never_authorizes_resubmission(
    trial: Rehearsal, evidence: dict[str, Evidence], monkeypatch: pytest.MonkeyPatch
) -> None:
    def unknown(*args: object) -> None:
        raise OSError("offline")

    def unexpected(*args: object) -> None:
        pytest.fail("write during unknown state")

    monkeypatch.setattr(trial.destination, "read", unknown)
    monkeypatch.setattr(trial.destination, "write", unexpected)
    with pytest.raises(OSError):
        trial.stage(evidence["first"], demo_rows(), "write")


def test_reject_mixed_evidence_and_unauthorized_deployment(
    trial: Rehearsal, evidence: dict[str, Evidence], tmp_path: Path
) -> None:
    first = evidence["first"]
    prepare(trial, first)
    candidate = trial.candidate(first.run_id)
    expires = datetime.now(UTC) + timedelta(hours=1)
    for role in ("owner", "ops"):
        with pytest.raises(ValueError):
            trial.approve(candidate, role, expires)
    with pytest.raises(ValueError):
        trial.approve(candidate, "reviewer", datetime.now(UTC))
    with pytest.raises(ValueError):
        Rehearsal(
            tmp_path,
            tenant="other",
            target="forecast",
            operator="ops",
            reviewer="reviewer",
            resolve=evidence.__getitem__,
        )
    with pytest.raises(ValueError):
        trial.approve(
            candidate.model_copy(update={"evidence": evidence["second"]}), "reviewer", expires
        )
    approval = trial.approve(candidate, "reviewer", expires)
    with pytest.raises(ValueError):
        trial.deploy(
            approval.model_copy(update={"expires": expires + timedelta(seconds=1)}), "ops", 0
        )
    with pytest.raises(ValueError):
        trial.deploy(approval, "reviewer", 0)
    for field in [
        "source_digest",
        "model_digest",
        "runtime_digest",
        "lineage_digest",
        "training_snapshot",
        "policy_digest",
        "scoring_snapshot",
        "assessment_digest",
    ]:
        evidence["first"] = first.model_copy(update={field: "a" * 64})
        with pytest.raises(ValueError):
            trial.deploy(approval, "ops", 0)
        assert trial.active() is None
    evidence["first"] = first
    trial.revoke(approval, "reviewer")
    with pytest.raises(ValueError, match="revoked"):
        trial.deploy(approval, "ops", 0)
    assert trial.active() is None


def test_single_generation_per_race_and_no_valid_fallback(
    trial: Rehearsal, evidence: dict[str, Evidence], tmp_path: Path
) -> None:
    expiry = datetime.now(UTC) + timedelta(hours=1)
    prepare(trial, evidence["first"])
    approval = trial.approve(trial.candidate("first"), "reviewer", expiry)

    def attempt(_: int) -> int:
        try:
            return open_trial(tmp_path, evidence).deploy(approval, "ops", 0).generation
        except ValueError as err:
            assert "generation" in str(err)
            return 0

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(attempt, range(2))) == [0, 1]
    trial.revoke(approval, "reviewer")
    with pytest.raises(ValueError, match="revoked"):
        trial.active()
    assert trial.rollback("ops", 1).state == "manual"
    assert trial.active() is None


def test_recovery_demo(tmp_path: Path) -> None:
    report = rehearse(tmp_path)
    assert report["simulated"] is True and report["generation"] == 3
    assert report["restored_run"] == "first"


def test_reject_invalid_scope_or_assessment_before_intent(
    trial: Rehearsal, evidence: dict[str, Evidence], tmp_path: Path
) -> None:
    initial = evidence["first"]
    for invalid in (
        {"owner": "reviewer"},
        {"eligible": False},
        {"target": "production"},
        {"tenant": "other"},
        {"valid_until": datetime.now(UTC)},
    ):
        evidence["first"] = initial.model_copy(update=invalid)
        with pytest.raises(ValueError):
            trial.stage(evidence["first"], demo_rows(), "write")
    with closing(connect_sqlite(tmp_path / "rehearsal.sqlite", read_only=True)) as db:
        assert db.execute("SELECT count(*) FROM attempts").fetchone()[0] == 0


def test_partial_write_leaves_no_rows_and_cannot_silently_move_to_another_attempt(
    trial: Rehearsal, evidence: dict[str, Evidence], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inject the fault on the writer's connection without altering the on-disk schema."""
    from collections.abc import Iterator
    from contextlib import contextmanager
    from sqlite3 import Connection, IntegrityError

    from ml_adapters import staging

    transaction = staging.transaction

    @contextmanager
    def faulty_write(path: Path, *, existing: bool = False) -> Iterator[Connection]:
        """Abort the first real insert inside the write transaction."""
        with transaction(path, existing=existing) as db:
            db.execute("""CREATE TEMP TRIGGER fail_after_insert AFTER INSERT ON main.scores
                       BEGIN SELECT RAISE(ABORT,'interrupted'); END""")
            yield db

    monkeypatch.setattr(staging, "transaction", faulty_write)
    with pytest.raises(IntegrityError):
        trial.stage(evidence["first"], demo_rows(), "initial")
    with closing(connect_sqlite(tmp_path / "stage.sqlite", read_only=True)) as db:
        assert db.execute("SELECT count(*) FROM scores").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM writes").fetchone()[0] == 0
    with pytest.raises(ValueError, match="reconcile"):
        trial.stage(evidence["first"], demo_rows(), "replacement")


def test_expired_predecessor_stops_instead_of_resuming(
    trial: Rehearsal, evidence: dict[str, Evidence], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for index, run in enumerate(("first", "second")):
        prepare(trial, evidence[run])
        proof = trial.approve(
            trial.candidate(run), "reviewer", datetime.now(UTC) + timedelta(hours=1)
        )
        trial.deploy(proof, "ops", index)
    later = datetime.now(UTC) + timedelta(hours=2)
    monkeypatch.setattr("ml_delivery.staging._now", lambda: later)
    with pytest.raises(ValueError):
        trial.active()
    assert trial.rollback("ops", 2).state == "manual"
    assert open_trial(tmp_path, evidence).active() is None


def test_repeat_deployment_preserves_recovery_target(
    trial: Rehearsal, evidence: dict[str, Evidence], tmp_path: Path
) -> None:
    """A refresh of review credentials must never consume the prior generation."""
    expiry = datetime.now(UTC) + timedelta(hours=1)
    for index, run in enumerate(("first", "second")):
        prepare(trial, evidence[run])
        approval = trial.approve(trial.candidate(run), "reviewer", expiry)
        trial.deploy(approval, "ops", index)
    renewal = trial.approve(trial.candidate("second"), "reviewer", expiry + timedelta(minutes=1))
    for repeated in (approval, renewal):
        with pytest.raises(ValueError, match="already active"):
            trial.deploy(repeated, "ops", 2)
    restored = open_trial(tmp_path, evidence).rollback("ops", 2)
    assert restored.generation == 3 and restored.state == "restored"
    assert restored.approval and restored.approval.candidate.evidence == evidence["first"]


def test_rollback_when_evidence_reader_fails_stops_after_restart(
    trial: Rehearsal, evidence: dict[str, Evidence], tmp_path: Path
) -> None:
    """An unavailable fallback cannot leave the current destination serving."""
    expiry = datetime.now(UTC) + timedelta(hours=1)
    for index, run in enumerate(("first", "second")):
        prepare(trial, evidence[run])
        proof = trial.approve(trial.candidate(run), "reviewer", expiry)
        trial.deploy(proof, "ops", index)

    def unavailable(run_id: str) -> Evidence:
        if run_id == "first":
            raise RuntimeError("private connection information")
        return evidence[run_id]

    trial.resolve = unavailable
    stopped = trial.rollback("ops", 2)
    assert stopped.state == "manual" and stopped.generation == 3
    assert stopped.approval is None
    assert open_trial(tmp_path, evidence).active() is None


@pytest.mark.parametrize("after_publish", [False, True])
def test_setup_restarts_only_for_original_scope(
    tmp_path: Path,
    evidence: dict[str, Evidence],
    monkeypatch: pytest.MonkeyPatch,
    after_publish: bool,
) -> None:
    """Crash before or after stage creation but before the controller commits readiness."""
    from ml_adapters.staging import SQLiteStage
    from ml_delivery import staging

    class Interrupted(SQLiteStage):
        def __init__(self, path: Path, *, initialize: bool, token: str | None = None) -> None:
            if after_publish:
                super().__init__(path, initialize=initialize, token=token)
            raise TimeoutError

    with monkeypatch.context() as patch:
        patch.setattr(staging, "SQLiteStage", Interrupted)
        with pytest.raises(TimeoutError):
            open_trial(tmp_path, evidence)
    assert (tmp_path / "stage.sqlite").exists() == after_publish
    with pytest.raises(ValueError, match="Wrong tenant"):
        Rehearsal(
            tmp_path,
            tenant="other",
            target="forecast",
            operator="ops",
            reviewer="reviewer",
            resolve=evidence.__getitem__,
        )
    restarted = open_trial(tmp_path, evidence)
    prepare(restarted, evidence["first"])
    assert restarted.candidate("first").evidence == evidence["first"]


def test_pending_setup_rejects_foreign_or_populated_stage(
    tmp_path: Path, evidence: dict[str, Evidence]
) -> None:
    """A valid name or a complete schema alone cannot establish ownership."""
    trial = open_trial(tmp_path, evidence)
    with closing(connect_sqlite(trial.path)) as db, db:
        db.execute("UPDATE stage_setup SET ready=0")
    with closing(connect_sqlite(tmp_path / "stage.sqlite")) as db, db:
        db.execute("INSERT INTO writes VALUES('other','x','y')")
    with pytest.raises(ValueError, match="not empty"):
        open_trial(tmp_path, evidence)
    with closing(connect_sqlite(tmp_path / "stage.sqlite")) as db, db:
        db.execute("DELETE FROM writes")
        db.execute("UPDATE owner SET token='foreign'")
    with pytest.raises(ValueError, match="Unclaimed"):
        open_trial(tmp_path, evidence)
    with closing(connect_sqlite(trial.path)) as db, db:
        db.execute("DELETE FROM stage_setup")
    with pytest.raises(ValueError, match="Unclaimed"):
        open_trial(tmp_path, evidence)


def test_setup_legacy_and_missing_stage(tmp_path: Path, evidence: dict[str, Evidence]) -> None:
    """Read a pre-token workspace but never recreate a missing destination."""
    trial = open_trial(tmp_path, evidence)
    prepare(trial, evidence["first"])
    with closing(connect_sqlite(trial.path)) as db, db:
        db.execute("DROP TABLE stage_setup")
    path = tmp_path / "stage.sqlite"
    with closing(connect_sqlite(path)) as db, db:
        db.execute("DROP TABLE owner")
    assert open_trial(tmp_path, evidence).candidate("first").evidence == evidence["first"]
    path.rename(tmp_path / "moved.sqlite")
    with pytest.raises(ValueError, match="missing"):
        open_trial(tmp_path, evidence)
    assert not path.exists()


def test_simultaneous_initializers_share_one_claim(
    tmp_path: Path, evidence: dict[str, Evidence]
) -> None:
    """A second opener can finish setup while the first waits for its lock."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        trials = list(pool.map(lambda _: open_trial(tmp_path, evidence), range(2)))
    prepare(trials[0], evidence["first"])
    assert trials[1].candidate("first").evidence == evidence["first"]


@pytest.mark.parametrize("operation", ["read", "write"])
def test_recheck_stage_owner_after_open(
    tmp_path: Path, evidence: dict[str, Evidence], operation: str
) -> None:
    """A replacement database must not receive a cross-workspace delivery."""
    first = open_trial(tmp_path, evidence)
    other = tmp_path / "other"
    Rehearsal(
        other,
        tenant="other",
        target="forecast",
        operator="ops",
        reviewer="reviewer",
        resolve=evidence.__getitem__,
    )
    destination = tmp_path / "stage.sqlite"
    (other / "stage.sqlite").replace(destination)
    with pytest.raises(ValueError, match="Unclaimed"):
        if operation == "read":
            first.destination.read(evidence["first"], "attempt")
        else:
            first.destination.write(evidence["first"], demo_rows(), "attempt")
    with closing(connect_sqlite(destination, read_only=True)) as db:
        assert db.execute("SELECT count(*) FROM scores").fetchone() == (0,)
        assert db.execute("SELECT count(*) FROM writes").fetchone() == (0,)


def test_recheck_controller_after_open(tmp_path: Path, evidence: dict[str, Evidence]) -> None:
    """Switching controllers even within a tenant cannot reassign the staging area."""
    first = open_trial(tmp_path, evidence)
    other = open_trial(tmp_path / "other", evidence)
    other.path.replace(first.path)
    with pytest.raises(ValueError, match="controller"):
        first.stage(evidence["first"], demo_rows(), "attempt")
    with closing(connect_sqlite(first.path, read_only=True)) as db:
        assert db.execute("SELECT count(*) FROM attempts").fetchone() == (0,)


def test_legacy_history_never_grants_operational_access(
    tmp_path: Path, evidence: dict[str, Evidence]
) -> None:
    """There is no proof that a pre-upgrade pair of SQLite files belongs together."""
    trial = open_trial(tmp_path, evidence)
    prepare(trial, evidence["first"])
    with closing(connect_sqlite(trial.path)) as db, db:
        db.execute("DROP TABLE stage_setup")
    with closing(connect_sqlite(tmp_path / "stage.sqlite")) as db, db:
        db.execute("DROP TABLE owner")
    legacy = open_trial(tmp_path, evidence)
    candidate = legacy.candidate("first")
    with pytest.raises(ValueError, match="history"):
        legacy.stage(evidence["second"], demo_rows(), "new")
    with pytest.raises(ValueError, match="history"):
        legacy.destination.write(evidence["second"], demo_rows(), "direct")
    with pytest.raises(ValueError, match="history"):
        legacy.approve(candidate, "reviewer", datetime.now(UTC) + timedelta(hours=1))
    with pytest.raises(ValueError, match="history"):
        legacy.active()
    with closing(connect_sqlite(trial.path, read_only=True)) as db:
        assert db.execute("SELECT count(*) FROM attempts").fetchone() == (2,)
