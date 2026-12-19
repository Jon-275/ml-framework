"""Rehearse only on private synthetic copies with stopped writers."""

import hashlib
import shutil
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest
from ml_adapters import SnapshotStore, control
from ml_contracts.errors import WITHHELD
from ml_delivery import assessment
from ml_delivery.models import public_policy
from ml_delivery.releases import promote_run
from ml_delivery.tabular_runner import run_tabular
from tests.test_automation import setup


def files(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file()
    }


def read_only(path: Path) -> sqlite3.Connection:
    assert not path.with_name(path.name + "-wal").exists()
    return sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)


def evidence(root: Path) -> tuple[object, ...]:
    with closing(read_only(root / "control.sqlite")) as db:
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
        active = db.execute("SELECT * FROM active_models ORDER BY model_id").fetchall()
        releases = db.execute("SELECT * FROM releases ORDER BY release_id").fetchall()
        events = db.execute("SELECT * FROM release_events ORDER BY operation_id").fetchall()
        successes = db.execute(
            "SELECT * FROM runs WHERE state='succeeded' ORDER BY run_id"
        ).fetchall()
        attempts = db.execute(
            "SELECT a.* FROM attempts a JOIN runs r ON a.run_id=r.run_id "
            "WHERE r.state='succeeded' ORDER BY a.run_id,a.attempt"
        ).fetchall()
        for job in successes:
            assert control.saved_run(root / "control.sqlite", job[0]).attempt == job[3]
    with closing(read_only(root / "assessments" / "audit.sqlite")) as db:
        claims = db.execute("SELECT * FROM claims ORDER BY member").fetchall()
    immutable = files(root)
    del immutable["control.sqlite"]
    assert len(active) == len(releases) == len(events) == 1 and len(claims) == 12
    assert len(successes) == 2 and sum(n.endswith("manifest.json") for n in immutable) == 2
    return active, releases, events, successes, attempts, claims, immutable


def legacy(root: Path) -> None:
    snapshot, model, _ = setup(root)
    assert model.lifecycle != "draft"
    policy = public_policy(model, min_events=20)
    run_tabular(root, model, snapshot, "synthetic", policy)
    assert promote_run(root, model, policy, "synthetic").activated
    plan, rows = assessment.example()
    assessment.evaluate(root, assessment.freeze(root, plan), rows)

    # Construct the earlier layout rather than just changing the version stamp.
    with closing(sqlite3.connect(root / "control.sqlite")) as db, db:
        db.executescript("""DROP TABLE notices;
        ALTER TABLE scheduler_state DROP COLUMN switch_version;
        ALTER TABLE scheduler_state DROP COLUMN lease_generation;
        ALTER TABLE occurrences DROP COLUMN lease_generation;
        ALTER TABLE occurrences DROP COLUMN lease_owner;
        ALTER TABLE occurrences DROP COLUMN lease_expires_at;
        ALTER TABLE occurrences DROP COLUMN next_attempt_at;
        ALTER TABLE occurrences DROP COLUMN code;
        ALTER TABLE occurrence_attempts DROP COLUMN worker;
        ALTER TABLE occurrence_attempts DROP COLUMN code;
        ALTER TABLE schedules DROP COLUMN last_labelled;
        PRAGMA user_version=4;""")
        db.execute(
            "INSERT INTO runs VALUES ('failure','fixture','failed',1,NULL,?)",
            ("ValueError: PRIVATE",),
        )
        db.execute(
            "INSERT INTO attempts VALUES ('failure',1,'failed','begin','end',?)",
            ("interrupted: ValueError",),
        )


def state(root: Path, version: int) -> str:
    with closing(read_only(root / "control.sqlite")) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (version,)
        columns = {r[1] for r in db.execute("PRAGMA table_info(scheduler_state)")}
        assert ("lease_generation" in columns) == (version >= 6)
        assert ("switch_version" in columns) == (version >= 8)
        names = {r[0] for r in db.execute("SELECT name FROM sqlite_schema")}
        for name in ("notices", "notices_by_state"):
            assert (name in names) == (version >= 7)
        expected = "ValueError: PRIVATE" if version < 6 else f"ValueError ({WITHHELD})"
        assert db.execute("SELECT error FROM runs WHERE run_id='failure'").fetchone() == (expected,)
        assert db.execute("SELECT error FROM attempts WHERE run_id='failure'").fetchone() == (
            "interrupted: ValueError",
        )
        return "\n".join(db.iterdump())


def test_upgrade_interrupt_resume_restore(tmp_path: Path) -> None:
    initial = tmp_path / "start"
    legacy(initial)
    original = state(initial, 4)
    retained = evidence(initial)
    hashes = files(initial)
    backup = shutil.copytree(initial, tmp_path / "backup")
    clean = shutil.copytree(backup, tmp_path / "clean")
    control.RunJournal(clean / "control.sqlite")
    final = state(clean, 8)
    assert evidence(clean) == retained

    working = shutil.copytree(backup, tmp_path / "working")
    database = working / "control.sqlite"
    redact = control._withhold_stored_messages

    def stop(db: sqlite3.Connection) -> None:
        redact(db)
        assert db.execute("SELECT error FROM runs WHERE run_id='failure'").fetchone() == (
            f"ValueError ({WITHHELD})",
        )
        raise InterruptedError

    with (
        patch.object(control, "_withhold_stored_messages", side_effect=stop),
        pytest.raises(InterruptedError),
    ):
        control.RunJournal(database)
    state(working, 5)
    assert evidence(working) == retained
    create = control._run_statements

    def fail_index(statements: tuple[str, ...]) -> Callable[[sqlite3.Connection], None]:
        def fail(db: sqlite3.Connection) -> None:
            db.execute(statements[0])
            assert db.execute("SELECT COUNT(*) FROM notices").fetchone() == (0,)
            raise InterruptedError

        return fail if statements == control._NOTICE_STATEMENTS else create(statements)

    with (
        patch.object(control, "_run_statements", side_effect=fail_index),
        pytest.raises(InterruptedError),
    ):
        control.RunJournal(database)
    state(working, 6)
    assert evidence(working) == retained
    for _ in range(2):
        control.RunJournal(database)
        assert state(working, 8) == final
        assert evidence(working) == retained

    for folder in (working, shutil.copytree(backup, tmp_path / "restored")):
        if folder != working:
            assert files(folder) == hashes
            assert state(folder, 4) == original
            assert evidence(folder) == retained
        for file in (folder / "snapshots").glob("*/manifest.json"):
            SnapshotStore(folder / "snapshots").load(file.parent.name)
        (result,) = (folder / "assessments" / "results").iterdir()
        assert assessment.inspect_result(folder, result.name).digest() == result.name
    assert files(backup) == files(initial) == hashes


def test_inventory_detects_substitutions(tmp_path: Path) -> None:
    initial = tmp_path / "source"
    legacy(initial)
    expected = evidence(initial)
    for fault in ("pointer", "claim", "manifest", "attempt"):
        root = shutil.copytree(initial, tmp_path / fault)
        if fault == "attempt":
            with closing(sqlite3.connect(root / "control.sqlite")) as db, db:
                db.execute("UPDATE attempts SET started_at='changed' WHERE state='succeeded'")
        elif fault == "manifest":
            next((root / "snapshots").glob("*/manifest.json")).write_text("{}")
        elif fault == "claim":
            with closing(sqlite3.connect(root / "assessments" / "audit.sqlite")) as db, db:
                db.execute("UPDATE claims SET result='changed' WHERE rowid=1")
        else:
            with closing(sqlite3.connect(root / "control.sqlite")) as db, db:
                db.execute("UPDATE active_models SET generation=generation+1")
        assert evidence(root) != expected
