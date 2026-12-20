"""A lost export cannot reopen the sealed observations."""

import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest
from ml_contracts import canonical_digest
from ml_contracts.sqlite import connect_sqlite
from ml_delivery import assessment

# Pinned example digest from the installed-package probe, independent of the worker.
EXAMPLE_RESULT = "eca989ae037fd44be17a0d73303b9ceb09d41d6003d2e1fe3ddbd644ec35e482"


def _exit_before_export(path: Path, data: str) -> None:
    """Stop the disposable worker at the first report write, without unwinding."""
    assert path.parent.name == "results" and path.name == EXAMPLE_RESULT
    os._exit(73)


def test_lost_export_consumes_the_whole_panel(tmp_path: Path) -> None:
    """Keep the plan ID outside the failed worker and check the durable seal twice."""
    plan, panel = assessment.example()
    plan_id = assessment.freeze(tmp_path, plan)
    worker = subprocess.run(
        [sys.executable, __file__, str(tmp_path), plan_id], timeout=30, check=False
    )
    assert worker.returncode == 73

    expected = {
        (
            canonical_digest([entity, cutoff.isoformat(), outcome.isoformat()]),
            plan_id,
            EXAMPLE_RESULT,
        )
        for entity, cutoff, outcome in (member.observation() for member in plan.population)
    }
    assert len(expected) == len(panel) == 12
    root = tmp_path / "assessments"

    def check_seal() -> None:
        """Read committed rows through a new connection, without asking for the result."""
        with closing(connect_sqlite(root / "audit.sqlite", read_only=True)) as db:
            claims = db.execute("SELECT member, plan, result FROM claims").fetchall()
        assert len(claims) == 12
        assert set(claims) == expected
        exports = root / "results"
        assert not exports.exists() or not list(exports.iterdir())

    check_seal()
    with patch.object(assessment, "compare", side_effect=AssertionError("reused panel")):
        with pytest.raises(ValueError, match="consumed"):
            assessment.evaluate(tmp_path, plan_id, panel)
    check_seal()


if __name__ == "__main__":
    with patch.object(assessment, "_save", _exit_before_export):
        assessment.evaluate(Path(sys.argv[1]), sys.argv[2], assessment.example()[1])


def test_migrate_twice_and_restore_report_after_commit(tmp_path: Path) -> None:
    """An old claim stays spent and the new seal survives a failed export."""
    import hashlib

    plan, rows = assessment.example()
    key = assessment.freeze(tmp_path, plan)
    db_path = tmp_path / "assessments/audit.sqlite"
    with closing(connect_sqlite(db_path)) as db, db:
        db.execute("CREATE TABLE claims(member TEXT PRIMARY KEY, plan TEXT NOT NULL, result TEXT)")
        db.execute("INSERT INTO claims VALUES('old','baseline','untouched')")
    with patch.object(assessment, "_save", side_effect=OSError("full")), pytest.raises(OSError):
        assessment.evaluate(tmp_path, key, rows)
    expected = assessment.compare(plan, rows).model_dump_json().encode()
    for _ in range(2):
        with closing(connect_sqlite(db_path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            assessment._upgrade(db)
            assert db.execute("SELECT result FROM claims WHERE member='old'").fetchone() == (
                "untouched",
            )
            assert db.execute("SELECT plan,result,body,checksum FROM reports").fetchall() == [
                (key, EXAMPLE_RESULT, expected, hashlib.sha256(expected).hexdigest())
            ]


def test_abort_at_every_statement(tmp_path: Path) -> None:
    """Interrupt every individual claim and both final writes, then reopen and retry."""
    import sqlite3

    plan, rows = assessment.example()
    key = assessment.freeze(tmp_path, plan)
    path = tmp_path / "assessments/audit.sqlite"
    with closing(connect_sqlite(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        assessment._upgrade(db)
    for table, operation, count in (
        ("claims", "INSERT", 12),
        ("claims", "UPDATE", 12),
        ("reports", "INSERT", 1),
    ):
        for limit in range(1, count + 1):
            with closing(connect_sqlite(path)) as db, db:
                db.execute("CREATE TABLE progress(n INTEGER)")
                db.execute("INSERT INTO progress VALUES(0)")
                db.execute(f"""CREATE TRIGGER fail AFTER {operation} ON {table}
                BEGIN UPDATE progress SET n=n+1;
                SELECT CASE WHEN (SELECT n FROM progress)={limit} THEN RAISE(ABORT,'interrupt') END;
                END""")
            with pytest.raises(sqlite3.IntegrityError, match="interrupt"):
                assessment.evaluate(tmp_path, key, rows)
            with closing(connect_sqlite(path)) as db, db:
                assert not db.execute("SELECT * FROM reports").fetchall()
                assert not db.execute("SELECT * FROM claims").fetchall()
                db.execute("DROP TRIGGER fail")
                db.execute("DROP TABLE progress")
    assert assessment.evaluate(tmp_path, key, rows).digest() == EXAMPLE_RESULT


def test_recover_from_plan_only(tmp_path: Path) -> None:
    """Repeat from a different interpreter without opening the panel or refitting."""
    import json

    plan, rows = assessment.example()
    key = assessment.freeze(tmp_path, plan)
    with patch.object(assessment, "_save", side_effect=OSError), pytest.raises(OSError):
        assessment.evaluate(tmp_path, key, rows)
    call = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml_delivery.cli",
            "--workspace",
            str(tmp_path),
            "recover-assessment",
            "--plan",
            key,
        ],
        check=True,
        capture_output=True,
    )
    assert json.loads(call.stdout)["candidate"] == EXAMPLE_RESULT
    out = tmp_path / "assessments/results" / EXAMPLE_RESULT
    before = out.stat()
    with patch.object(assessment, "compare", side_effect=AssertionError):
        assert assessment.recover(tmp_path, key) == assessment.inspect_result(
            tmp_path, EXAMPLE_RESULT
        )
    assert before.st_ino == out.stat().st_ino
    assert out.read_bytes() == assessment.compare(plan, rows).model_dump_json().encode()


@pytest.mark.parametrize(
    "statement",
    [
        "DELETE FROM claims WHERE rowid=1",
        "UPDATE claims SET plan='other' WHERE rowid=2",
        "UPDATE claims SET result=NULL WHERE rowid=3",
        "INSERT INTO claims SELECT 'extra',plan,result FROM claims LIMIT 1",
        "UPDATE reports SET checksum='bad'",
        "UPDATE reports SET body=x'21'",
        "DELETE FROM reports",
        "INSERT INTO historical_reports SELECT plan,result FROM reports",
        "PRAGMA user_version=0",
    ],
)
def test_invalid_seal_never_exports(tmp_path: Path, statement: str) -> None:
    """Incomplete or mixed claims and missing evidence prevent all disclosure."""
    plan, rows = assessment.example()
    key = assessment.freeze(tmp_path, plan)
    assessment.evaluate(tmp_path, key, rows)
    out = tmp_path / "assessments/results" / EXAMPLE_RESULT
    with closing(connect_sqlite(tmp_path / "assessments/audit.sqlite")) as db, db:
        db.execute(statement)
    with pytest.raises(ValueError):
        assessment.inspect_result(tmp_path, EXAMPLE_RESULT)
    out.unlink()
    with pytest.raises(ValueError):
        assessment.recover(tmp_path, key)
    assert not out.exists()


@pytest.mark.timeout(5)
@pytest.mark.parametrize("kind", ["symlink", "fifo"])
def test_recovery_requires_regular_plan(tmp_path: Path, kind: str) -> None:
    """Reject a substituted plan without waiting for a writer or exporting a report."""
    plan, rows = assessment.example()
    key = assessment.freeze(tmp_path, plan)
    expected = assessment.evaluate(tmp_path, key, rows)
    root = tmp_path / "assessments"
    out = root / "results" / EXAMPLE_RESULT
    out.unlink()
    path = root / "plans" / key
    original = path.rename(tmp_path / "original")
    if kind == "symlink":
        path.symlink_to(original)
    else:
        os.mkfifo(path)

    with pytest.raises((ValueError, OSError)):
        assessment.recover(tmp_path, key)
    assert not out.exists()
    path.unlink()
    original.rename(path)
    assert assessment.recover(tmp_path, key) == expected
    assert out.read_bytes() == expected.model_dump_json().encode()


@pytest.mark.parametrize("conflict", ["equivalent", "symlink", "other"])
def test_keep_conflicting_destination(tmp_path: Path, conflict: str) -> None:
    """Only a regular file with exactly the sealed bytes can count as a retry."""
    plan, rows = assessment.example()
    key = assessment.freeze(tmp_path, plan)
    assessment.evaluate(tmp_path, key, rows)
    out = tmp_path / "assessments/results" / EXAMPLE_RESULT
    if conflict == "symlink":
        out.symlink_to(out.rename(tmp_path / "original"))
    else:
        out.write_bytes(out.read_bytes() + b" " if conflict == "equivalent" else b"other")
    before = out.read_bytes()
    for action, identifier in [
        (assessment.recover, key),
        (assessment.inspect_result, EXAMPLE_RESULT),
    ]:
        with pytest.raises((ValueError, OSError)):
            action(tmp_path, identifier)
    assert out.read_bytes() == before


@pytest.mark.parametrize("failure", ["precommit", "postcommit", "partial", "lost_reply"])
def test_restore_after_interruption(tmp_path: Path, failure: str) -> None:
    """Restore a stopped writer and its files, then recover from that state alone."""
    import shutil

    source, restored = tmp_path / "original", tmp_path / "restored"
    plan, rows = assessment.example()
    key = assessment.freeze(source, plan)
    expected = assessment.compare(plan, rows)
    save = assessment._save

    def interrupt(path: Path, data: str) -> None:
        """Emulate a stopped exporter at each boundary of private and public files."""
        if failure == "partial":
            path.parent.mkdir()
            (path.parent / "unpublished").write_bytes(data[:12].encode())
        if failure == "lost_reply":
            save(path, data)
        raise OSError("interrupted")

    with (
        patch.object(assessment, "_save", interrupt),
        patch.object(
            assessment,
            "compare",
            side_effect=OSError("interrupted") if failure == "precommit" else None,
            return_value=expected,
        ),
        pytest.raises(OSError, match="interrupted"),
    ):
        assessment.evaluate(source, key, rows)
    shutil.copytree(source, restored)
    out = restored / "assessments/results" / EXAMPLE_RESULT
    assert out.exists() == (failure == "lost_reply")
    if failure == "precommit":
        assert assessment.evaluate(restored, key, rows) == expected
    with patch.object(assessment, "compare", side_effect=AssertionError):
        for _ in range(2):
            assert assessment.recover(restored, key) == expected
            assert out.read_bytes() == expected.model_dump_json().encode()
            with pytest.raises(ValueError, match="consumed"):
                assessment.evaluate(restored, key, rows)
    assert assessment.inspect_result(restored, EXAMPLE_RESULT) == expected
    with closing(connect_sqlite(restored / "assessments/audit.sqlite", read_only=True)) as db:
        assert db.execute(
            "SELECT plan,result,count(*) FROM claims GROUP BY plan,result"
        ).fetchall() == [(key, EXAMPLE_RESULT, 12)]
        assert db.execute("SELECT body FROM reports").fetchall() == [(out.read_bytes(),)]


def test_historical_report_cannot_be_reconstructed(tmp_path: Path) -> None:
    """Require original legacy bytes before and after migration, even on retry."""
    plan, rows = assessment.example()
    key = assessment.freeze(tmp_path, plan)
    body = assessment.compare(plan, rows)
    root = tmp_path / "assessments"
    out = root / "results" / EXAMPLE_RESULT
    with closing(connect_sqlite(root / "audit.sqlite")) as db, db:
        db.execute("CREATE TABLE claims(member TEXT PRIMARY KEY, plan TEXT NOT NULL, result TEXT)")
        db.executemany(
            "INSERT INTO claims VALUES (?,?,?)",
            ((member, key, EXAMPLE_RESULT) for member in assessment._members(plan)),
        )
    for _ in range(2):
        assessment._save(out, body.model_dump_json())
        assert (
            assessment.inspect_result(tmp_path, EXAMPLE_RESULT)
            == assessment.recover(tmp_path, key)
            == body
        )
        out.unlink()
        with pytest.raises(FileNotFoundError):
            assessment.recover(tmp_path, key)
        with pytest.raises(ValueError, match="consumed"):
            assessment.evaluate(tmp_path, key, rows)
        assert not out.exists()
        with closing(connect_sqlite(root / "audit.sqlite")) as db, db:
            db.execute("BEGIN IMMEDIATE")
            assessment._upgrade(db)
            assert db.execute("SELECT * FROM historical_reports").fetchall() == [
                (key, EXAMPLE_RESULT)
            ]
            assert not db.execute("SELECT * FROM reports").fetchall()


@pytest.mark.parametrize(
    "fault",
    [
        "BEFORE INSERT ON claims BEGIN SELECT RAISE(IGNORE); END",
        "BEFORE INSERT ON reports BEGIN SELECT RAISE(IGNORE); END",
        "AFTER INSERT ON reports BEGIN UPDATE reports SET body=x'21'; END",
        "AFTER INSERT ON reports BEGIN UPDATE claims SET result='other'; END",
    ],
)
def test_no_disclosure_after_silent_write_loss(tmp_path: Path, fault: str) -> None:
    """A completed SQL statement alone cannot prove a durable matching seal."""
    root = tmp_path / "assessments"
    plan, rows = assessment.example()
    key = assessment.freeze(tmp_path, plan)
    with closing(connect_sqlite(root / "audit.sqlite")) as db, db:
        db.execute("BEGIN IMMEDIATE")
        assessment._upgrade(db)
        db.execute(f"CREATE TRIGGER fault {fault}")
    with pytest.raises(ValueError):
        assessment.evaluate(tmp_path, key, rows)
    assert not (root / "results").exists()
    with closing(connect_sqlite(root / "audit.sqlite")) as db, db:
        assert not db.execute("SELECT * FROM reports").fetchall()
        assert not db.execute("SELECT * FROM claims").fetchall()
        db.execute("DROP TRIGGER fault")
    assert assessment.evaluate(tmp_path, key, rows).digest() == EXAMPLE_RESULT
