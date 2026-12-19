"""Check incident controls against independent synthetic expectations."""

import io
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stdout
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import pytest
from examples import shadow_retraining as s
from ml_contracts.sqlite import connect_sqlite


def test_drill_has_no_live_effects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    marker = tmp_path / "control.sqlite"
    marker.write_text("PRIVATE")
    out = io.StringIO()
    with (
        patch("socket.socket.connect", side_effect=AssertionError),
        patch("subprocess.Popen", side_effect=AssertionError),
        redirect_stdout(out),
    ):
        assert s.main() == 0
    assert json.loads(out.getvalue()) == dict(
        reports=9,
        missed=1,
        dismissed=1,
        requests=1,
        canceled=1,
        restored=1,
        queued=0,
        drift=2,
        gaps=1,
        authorized=False,
    )
    assert list(tmp_path.iterdir()) == [marker] and marker.read_text() == "PRIVATE"


def test_revisions_replay_and_conflict(tmp_path: Path) -> None:
    with closing(connect_sqlite(tmp_path / "trial")) as db:
        s.initialize(db)
        expected = [
            (1, 0, 99, 0, 0, 0),
            (0, 0, 100, 0, 1, 0),
            (0, 0, 99, 1, 1, 1),
            (0, 1, 99, 0, 1, 1),
            (0, 0, 100, 0, 1, 1),
        ]
        for day, counts in enumerate(expected, 30):
            r = s.record(db, "delayed", day)
            assert (r.missing, r.unknown, r.zeros, r.ones, r.first_late, r.corrected) == counts
            assert not r.authorized and r.current == 100
        snapshot = list(db.iterdump())
        for day in (34, 32, 33, 31, 30):
            s.record(db, "delayed", day)
        assert list(db.iterdump()) == snapshot
        assert "PRIVATE" not in repr(snapshot)
        original = s.history

        def changed() -> tuple[s.Revision, ...]:
            return (*original(), s.revision(1, 29, 1))

        with patch.object(s, "history", changed), pytest.raises(ValueError):
            s.record(db, "delayed", 31)
        assert list(db.iterdump()) == snapshot
        db.execute("UPDATE reports SET data='PRIVATE' WHERE day=32")
        db.commit()
        with pytest.raises(ValueError):
            s.record(db, "delayed", 32)


def test_approval_is_atomic_and_terminal(tmp_path: Path) -> None:
    path = tmp_path / "shadow"
    with closing(connect_sqlite(path)) as db:
        s.initialize(db)
        for name in ("confirmed", "false", "missed", "delayed"):
            s.record(db, name, 30)
            with pytest.raises(ValueError):
                s.transition(db, name, "approve")
        s.transition(db, "false", "dismiss")
        s.transition(db, "missed", "discover")
        for case in ("false", "delayed", "missed"):
            with pytest.raises(ValueError):
                s.transition(db, case, "confirm")
        s.transition(db, "confirmed", "confirm")
        db.execute("""CREATE TRIGGER fail BEFORE INSERT ON requests
            BEGIN SELECT RAISE(ABORT,'interrupted'); END""")
        with pytest.raises(sqlite3.IntegrityError):
            s.transition(db, "confirmed", "approve")
        assert db.execute("SELECT count(*) FROM events WHERE action='approve'").fetchone() == (0,)
        db.execute("DROP TRIGGER fail")
    barrier = Barrier(2)

    def submit() -> None:
        with closing(connect_sqlite(path)) as db:
            barrier.wait(timeout=15)
            s.transition(db, "confirmed", "approve")

    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(submit) for _ in range(2)]
        for future in futures:
            future.result(timeout=25)
    with closing(connect_sqlite(path)) as db:
        assert db.execute("SELECT state FROM requests").fetchall() == [("queued",)]
        with pytest.raises(ValueError):
            s.transition(db, "confirmed", "restore")
        for action in ("cancel", "restore"):
            s.transition(db, "confirmed", action)
        retained = list(db.iterdump())
        for action in ("confirm", "approve", "cancel", "restore"):
            s.transition(db, "confirmed", action)
        s.record(db, "confirmed", 30)
        assert list(db.iterdump()) == retained
        assert db.execute("SELECT state FROM requests").fetchall() == [("canceled",)]
        assert db.execute(
            "SELECT action FROM events WHERE scenario='confirmed' ORDER BY rowid"
        ).fetchall() == [(x,) for x in ("confirm", "approve", "cancel", "restore")]


@pytest.mark.parametrize("damage", ["queue", "preview", "alert", "revision"])
def test_corrupt_replay_is_refused(damage: str) -> None:
    with closing(connect_sqlite(":memory:")) as db:
        s.rehearse(db)
        if damage == "queue":
            db.execute("DELETE FROM requests")
        elif damage == "preview":
            db.execute("UPDATE simulation SET preview='candidate'")
        elif damage == "alert":
            db.execute("DELETE FROM alerts WHERE scenario='confirmed'")
        else:
            db.execute(
                "UPDATE reports SET revision='changed' WHERE scenario='confirmed' AND day=30"
            )
        db.commit()
        retained = list(db.iterdump())
        with pytest.raises(ValueError):
            s.transition(db, "confirmed", "approve")
        assert retained == list(db.iterdump())


def test_preview_is_separate_from_incumbent() -> None:
    with closing(connect_sqlite(":memory:")) as db:
        s.initialize(db)
        s.record(db, "confirmed", 30)
        s.transition(db, "confirmed", "confirm")
        assert db.execute("SELECT * FROM requests").fetchall() == []
        s.transition(db, "confirmed", "approve")
        assert db.execute("SELECT * FROM simulation").fetchall() == [(s.INCUMBENT, "candidate")]
        s.transition(db, "confirmed", "cancel")
        s.transition(db, "confirmed", "restore")
        assert db.execute("SELECT * FROM simulation").fetchall() == [(s.INCUMBENT, s.INCUMBENT)]


def test_repeated_cutoff_and_lost_alert() -> None:
    with closing(connect_sqlite(":memory:")) as db:
        s.initialize(db)
        for case, shift in (("missed", 0.09), ("false", 0.10), ("confirmed", 0.12)):
            assert s.record(db, case, 30).variation == shift
        assert s.record(db, "confirmed", 31).variation == 0.12
        assert db.execute(
            "SELECT count(DISTINCT revision) FROM reports WHERE scenario='confirmed'"
        ).fetchone() == (1,)
        s.record(db, "delayed", 30)
        with db:
            db.execute("DELETE FROM alerts WHERE kind='gap'")
        with pytest.raises(ValueError, match="alert"):
            s.record(db, "delayed", 30)
