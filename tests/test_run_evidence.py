"""Read a stopped copy with independent pins, no migrations or estimator loading."""

import hashlib
import json
import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import joblib
import pytest
from ml_adapters import SnapshotStore, control
from ml_delivery import demo
from ml_delivery import run_evidence as evidence
from ml_delivery.runner import run_experiment


def inventory(root: Path) -> dict[Path, bytes]:
    return {
        p.relative_to(root): hashlib.sha256(p.read_bytes()).digest()
        for p in root.rglob("*")
        if p.is_file()
    }


def test_racing_completions_and_rollback(tmp_path: Path) -> None:
    path = tmp_path / "control.sqlite"
    owner = control.RunJournal(path)
    owner.begin("job", "key")
    owner.fail("job", 1, "first")
    owner.begin("job", "key")
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE TRIGGER abort_finish BEFORE UPDATE ON attempts "
            "BEGIN SELECT RAISE(ABORT,'refused'); END"
        )
    with pytest.raises(sqlite3.IntegrityError):
        owner.finish("job", 2, "failure")
    assert owner.status("job")["state"] == "running"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DROP TRIGGER abort_finish")
    ready = Barrier(2)

    def finish(value: str) -> str:
        journal = control.RunJournal(path)
        ready.wait(timeout=10)
        try:
            journal.finish("job", 2, value)
        except ValueError as error:
            assert "current" in str(error)
            return ""
        return value

    with ThreadPoolExecutor(2) as pool:
        winners = [v for v in pool.map(finish, ('{"a":1}', '{"b":2}')) if v]
    assert len(winners) == 1
    with pytest.raises(ValueError):
        owner.finish("job", 1, "late")
    assert control.RunJournal(path).completed("job") == winners[0]
    assert control.saved_run(path, "job") == control.SavedRun("job", "key", 2, winners[0])


@pytest.mark.parametrize("action", ["finish", "fail"])
@pytest.mark.parametrize("damage", ["missing", "terminal", "newer", "ended"])
def test_incomplete_detail_cannot_commit(tmp_path: Path, action: str, damage: str) -> None:
    path = tmp_path / "control.sqlite"
    journal = control.RunJournal(path)
    journal.begin("job", "key")
    with closing(sqlite3.connect(path)) as db, db:
        if damage == "missing":
            db.execute("DELETE FROM attempts")
        elif damage == "terminal":
            db.execute("UPDATE attempts SET state='failed'")
        elif damage == "ended":
            db.execute("UPDATE attempts SET finished_at='end'")
        else:
            db.execute("INSERT INTO attempts VALUES('job',2,'running','start',NULL,NULL)")
    with pytest.raises(ValueError):
        getattr(journal, action)("job", 1, "bad")
    assert journal.status("job")["state"] == "running"


def test_legacy_index_matches_independent_scan(tmp_path: Path) -> None:
    path = tmp_path / "a ?#.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""PRAGMA user_version=1;
CREATE TABLE runs(run_id TEXT PRIMARY KEY,binding TEXT,state TEXT,
 attempts INTEGER,result_json TEXT,error TEXT);
CREATE TABLE attempts(run_id TEXT,attempt INTEGER,state TEXT,started_at TEXT,
 finished_at TEXT,error TEXT,PRIMARY KEY(run_id,attempt));""")
        for key in (
            "ok",
            "other",
            "failed",
            "running",
            "no detail",
            "no end",
            "late",
            "newer",
            "blank",
            "empty",
            "detail error",
            "run error",
            "' OR 1=1 --",
        ):
            state = key if key in ("failed", "running") else "succeeded"
            db.execute(
                "INSERT INTO runs VALUES(?,?,?,2,?,NULL)",
                (key, "b" + key, state, json.dumps([key])),
            )
            db.execute("INSERT INTO attempts VALUES(?,1,'failed','start','end','PRIVATE')", (key,))
            if key != "no detail":
                db.execute(
                    "INSERT INTO attempts VALUES(?,2,?,'start',?,NULL)",
                    (key, state if key != "late" else "failed", None if key == "no end" else "end"),
                )
        db.execute("INSERT INTO attempts VALUES('newer',3,'running','start',NULL,NULL)")
        db.execute("UPDATE attempts SET finished_at='' WHERE run_id='empty'")
        db.execute("UPDATE attempts SET finished_at=' ' WHERE run_id='blank'")
        db.execute("UPDATE attempts SET error='failed' WHERE run_id='detail error'")
        db.execute("UPDATE runs SET error='failed' WHERE run_id='run error'")
        db.execute("PRAGMA automatic_index=OFF")
        sql = """SELECT r.run_id,r.binding,a.attempt,r.result_json FROM runs r NOT INDEXED
            JOIN attempts a NOT INDEXED ON a.run_id=r.run_id WHERE a.attempt=r.attempts
            AND r.state='succeeded' AND a.state='succeeded' AND typeof(a.finished_at)='text'
            AND trim(a.finished_at,char(9,10,11,12,13,32))<>''
            AND typeof(r.attempts)='integer' AND r.attempts>0
            AND r.error IS NULL AND a.error IS NULL
            AND NOT EXISTS(SELECT 1 FROM attempts x NOT INDEXED
            WHERE x.run_id=r.run_id AND x.attempt>a.attempt)"""
        full = [control.SavedRun(*row) for row in db.execute(sql)]
        assert sum("SCAN" in r[3] for r in db.execute("EXPLAIN QUERY PLAN " + sql)) == 3
        plans = [r[3] for r in db.execute("EXPLAIN QUERY PLAN " + control.SAVED_RUN, ("ok",))]
        assert all(any(f"SEARCH {alias} USING" in plan for plan in plans) for alias in ("r", "a"))
        assert not any("SCAN" in plan for plan in plans)
    before = inventory(tmp_path)
    assert [control.saved_run(path, item.run_id) for item in full] == full
    assert len(full) == 3
    for name in (
        "absent",
        "failed",
        "running",
        "no detail",
        "no end",
        "late",
        "newer",
        "blank",
        "empty",
        "detail error",
        "run error",
    ):
        with pytest.raises(ValueError):
            control.saved_run(path, name)
    assert inventory(tmp_path) == before


def test_binary_receipt(
    demo_workspace: tuple[Path, dict[str, str]], tmp_path_factory: pytest.TempPathFactory
) -> None:
    root, prepared = demo_workspace
    snapshot = prepared["database_snapshot"]
    manifest, _ = SnapshotStore(root / "snapshots").load(snapshot)
    args = (
        root,
        demo.demo_model(manifest.spec),
        demo.demo_policy(min_events=10),
        snapshot,
        "saved",
    )
    with (
        patch.object(control.RunJournal, "finish", side_effect=RuntimeError("PRIVATE")),
        pytest.raises(RuntimeError),
    ):
        run_experiment(*args)
    result = run_experiment(*args)
    path = root / "control.sqlite"
    pin = evidence.Receipt("saved", 2, control.saved_run(path, "saved").binding, result.digest())
    before = inventory(root)
    with patch.object(joblib, "load", side_effect=AssertionError):
        assert evidence.inspect_run(root, pin) == result
        for changed in (
            replace(pin, run_id="other"),
            replace(pin, attempt=1),
            replace(pin, binding="b" * 64),
            replace(pin, digest="0" * 64),
        ):
            with pytest.raises(ValueError):
                evidence.inspect_run(root, changed)
        for fault in (
            "candidate",
            "baseline",
            "directory",
            "link",
            "wal",
            "future",
            "role",
            "decision",
            "raw",
            "binding",
            "temporary",
            "missing",
            "attempt",
            "schema",
        ):
            folder = shutil.copytree(root, tmp_path_factory.mktemp("damage") / "copy")
            dbfile = folder / "control.sqlite"
            artifacts = folder / "artifacts"
            candidate = artifacts / f"{result.artifact_sha256}.joblib"
            current = pin
            if fault == "candidate":
                candidate.write_bytes(b"PRIVATE")
            elif fault == "baseline":
                (artifacts / f"{result.baseline_sha256}.joblib").unlink()
            elif fault == "directory":
                shutil.rmtree(artifacts)
            elif fault == "link":
                candidate.unlink()
                candidate.symlink_to(root / "artifacts" / candidate.name)
            elif fault == "wal":
                dbfile.with_suffix(".sqlite-wal").write_bytes(b"PRIVATE")
            elif fault == "temporary":
                candidate.rename(artifacts / ".artifact-half")
            elif fault == "missing":
                dbfile.unlink()
            else:
                with closing(sqlite3.connect(dbfile)) as db, db:
                    if fault == "future":
                        db.execute("PRAGMA user_version=99")
                    elif fault == "schema":
                        db.execute("DROP TABLE attempts")
                    elif fault == "attempt":
                        db.execute("UPDATE attempts SET state='failed' WHERE attempt=2")
                    elif fault == "binding":
                        db.execute("UPDATE runs SET binding=?", ("a" * 64,))
                        current = replace(pin, binding="a" * 64)
                    elif fault == "raw":
                        db.execute("UPDATE runs SET result_json='PRIVATE'")
                    else:
                        altered = result.model_copy(
                            update={"candidate": result.baseline}
                            if fault == "role"
                            else {
                                "decision": result.decision.model_copy(
                                    update={"candidate_evaluation_digest": "a" * 64}
                                )
                            }
                        )
                        db.execute("UPDATE runs SET result_json=?", (altered.model_dump_json(),))
                        current = replace(pin, digest=altered.digest())
            damaged = inventory(folder)
            with pytest.raises(ValueError, match="withheld") as error:
                evidence.inspect_run(folder, current)
            assert "PRIVATE" not in str(error.value)
            assert inventory(folder) == damaged
        assert evidence.inspect_run(root, pin) == result
    assert inventory(root) == before
