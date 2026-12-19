"""A successful attempt and its original inventory survive the same faults."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from ml_adapters.control import RunJournal, saved_inventory
from ml_adapters.run_inventory import AttemptInventory, capture_inventory
from ml_contracts import canonical_digest
from ml_contracts.sqlite import connect_sqlite
from ml_delivery.execution import Execution, RunIdentity


@settings(max_examples=16, deadline=None)
@example(["abort", "complete", "fail", "abandon", "complete"])
@given(st.lists(st.sampled_from(["complete", "fail", "abort", "abandon"]), max_size=6))
def test_inventory_follows_successful_attempts(steps: list[str]) -> None:
    """Reopen after each rebuild, including a failed insert after both status writes."""
    with TemporaryDirectory() as folder:
        root = Path(folder)
        database = root / "control.sqlite"
        legacy = RunJournal(database)
        legacy.begin("legacy", "binding")
        legacy.finish("legacy", 1, "{}")
        expected: list[int] = []
        identity = RunIdentity(run_id="trial", snapshot_id="snap")
        for number, step in enumerate(["complete", *steps], start=1):
            work = Execution(root, identity, {"runtime": "a" * 64}, reusable=False)
            assert work.start.attempt == number
            if step == "complete":
                with work:
                    work.finish(identity)
                expected.append(number)
            elif step == "fail":
                with pytest.raises(RuntimeError), work:
                    raise RuntimeError("crash")
            elif step == "abort":
                with closing(connect_sqlite(database)) as db, db:
                    db.execute("""CREATE TRIGGER stop_insert AFTER INSERT ON run_inventories
                                  BEGIN SELECT RAISE(ABORT, 'interruption'); END""")
                with pytest.raises(sqlite3.IntegrityError), work:
                    work.finish(identity)
                with closing(connect_sqlite(database)) as db, db:
                    db.execute("DROP TRIGGER stop_insert")
            assert RunJournal(database).completed("legacy") == "{}"
            with closing(connect_sqlite(database, read_only=True)) as db:
                rows = db.execute(
                    "SELECT run_id, attempt, payload, digest FROM run_inventories ORDER BY attempt"
                ).fetchall()
                assert [row[1] for row in rows] == expected
                assert db.execute(
                    "SELECT attempt FROM attempts WHERE run_id='trial' AND state='succeeded' "
                    "ORDER BY attempt"
                ).fetchall() == [(n,) for n in expected]
                for key, attempt, payload, digest in rows:
                    record = json.loads(payload)
                    assert key == record["run_id"] == "trial"
                    assert record["attempt"] == attempt
                    assert record["binding"] == work.binding
                    assert record["result_digest"] == identity.digest()
                    assert canonical_digest(record) == digest


def test_inventory_requires_the_same_typed_result(tmp_path: Path) -> None:
    """Reject swapped snapshots and commit the original using its contract digest."""

    class Result(RunIdentity):
        """A later field keeps the original result digest when unset."""

        DIGEST_OMITS_WHEN_UNSET = frozenset({"detail"})
        detail: str | None = None

    path = tmp_path / "control.sqlite"
    journal = RunJournal(path)
    binding = "a" * 64
    journal.begin("trial", binding)
    original = Result(run_id="trial", snapshot_id="one")
    other = Result(run_id="trial", snapshot_id="two")
    wrong_run = Result(run_id="other", snapshot_id="one")
    pin = AttemptInventory(
        run_id="trial",
        attempt=1,
        binding=binding,
        result_digest=original.digest(),
        inventory=capture_inventory(),
    )
    assert pin.result_digest != canonical_digest(json.loads(original.model_dump_json()))
    with pytest.raises(ValueError, match="inventory"):
        journal.finish("trial", 1, other.model_dump_json(), inventory=pin)
    with pytest.raises(ValueError, match="inventory"):
        journal.finish("trial", 1, original)
    with pytest.raises(ValueError, match="digest"):
        journal.finish("trial", 1, other, inventory=pin)
    with pytest.raises(ValueError, match="another run"):
        journal.finish(
            "trial",
            1,
            wrong_run,
            inventory=pin.model_copy(update={"result_digest": wrong_run.digest()}),
        )
    assert journal.status("trial")["state"] == "running"
    assert saved_inventory(path, "trial", 1) is None
    journal.finish("trial", 1, original, inventory=pin)
    assert journal.begin("trial", binding).cached_json == original.model_dump_json()
    assert saved_inventory(path, "trial", 1) == pin


def test_first_commit_rollback_and_competing_completions(tmp_path: Path) -> None:
    """A failed first write leaves no migration. Only the winning receipt survives."""
    path = tmp_path / "control.sqlite"
    journal = RunJournal(path)
    binding = "a" * 64
    journal.begin("trial", binding)
    original = RunIdentity(run_id="trial", snapshot_id="original")
    pin = AttemptInventory(
        run_id="trial",
        attempt=1,
        binding=binding,
        result_digest=original.digest(),
        inventory=capture_inventory(),
    )
    with patch.object(AttemptInventory, "digest", side_effect=OSError), pytest.raises(OSError):
        journal.finish("trial", 1, original, inventory=pin)
    assert journal.status("trial")["state"] == "running"
    with closing(connect_sqlite(path, read_only=True)) as db:
        assert not db.execute("SELECT 1 FROM sqlite_schema WHERE name='run_inventories'").fetchall()
    for changes in ({"run_id": "other"}, {"attempt": 2}, {"binding": "b" * 64}):
        with pytest.raises(ValueError):
            journal.finish("trial", 1, original, inventory=pin.model_copy(update=changes))
    journal.begin("trial", binding)
    with pytest.raises(ValueError, match="current"):
        journal.finish("trial", 1, original, inventory=pin)

    barrier = Barrier(2)

    def complete(snapshot: str) -> bool:
        """Race two distinct results against the same current attempt."""
        result = RunIdentity(run_id="trial", snapshot_id=snapshot)
        current = pin.model_copy(update={"attempt": 2, "result_digest": result.digest()})
        barrier.wait(timeout=10)
        try:
            journal.finish("trial", 2, result, inventory=current)
        except ValueError as error:
            assert "current" in str(error)
            return False
        return True

    with ThreadPoolExecutor(2) as pool:
        assert sum(pool.map(complete, ["first", "second"])) == 1
    winner = RunIdentity.model_validate_json(journal.completed("trial"))
    with closing(connect_sqlite(path, read_only=True)) as db:
        (payload,) = db.execute("SELECT payload FROM run_inventories").fetchall()
    saved = AttemptInventory.model_validate_json(payload[0])
    assert saved.attempt == 2
    assert saved.result_digest == winner.digest()


@pytest.mark.parametrize(
    "damage",
    [
        "DELETE FROM run_inventories",
        "UPDATE run_inventories SET payload=payload || ' '",
        "UPDATE run_inventories SET digest='other'",
        "UPDATE runs SET binding='other'",
        "UPDATE runs SET result_json='{}'",
        "UPDATE runs SET state='failed'",
        "UPDATE runs SET attempts=99",
        "UPDATE attempts SET state='failed'",
        "UPDATE attempts SET finished_at=NULL",
    ],
)
def test_inventory_readback_after_trigger(tmp_path: Path, damage: str) -> None:
    """An insert can report success even when a trigger removes evidence or breaks its link."""
    prior = RunIdentity(run_id="prior", snapshot_id="snap")
    with Execution(tmp_path, prior, {}) as first:
        first.finish(prior)
    journal = first.journal
    with journal._connect() as db:
        db.execute(
            "CREATE TRIGGER fault AFTER INSERT ON run_inventories BEGIN "
            + damage
            + " WHERE run_id=NEW.run_id; END"
        )
    identity = RunIdentity(run_id="trial", snapshot_id="snap")
    with pytest.raises(ValueError, match="inventory"), Execution(tmp_path, identity, {}) as work:
        work.finish(identity)
    assert journal.status("trial")["state"] == "failed"
    assert journal.completed("prior") == prior.model_dump_json()
    with journal._connect() as db:
        assert db.execute("SELECT run_id, attempt FROM run_inventories").fetchall() == [
            ("prior", 1)
        ]
        assert db.execute("SELECT result_json FROM runs WHERE run_id='trial'").fetchone() == (None,)
        db.execute("DROP TRIGGER fault")
    with Execution(tmp_path, identity, {}) as retry:
        assert retry.start.attempt == 2
        retry.finish(identity)
    assert journal.completed("trial") == identity.model_dump_json()
