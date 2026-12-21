"""Exercise request recovery and durable fences using the sealed T10 example."""

import sqlite3
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from ml_contracts.sqlite import connect_sqlite
from ml_contracts.workflow import RequestBinding

SEALED = RequestBinding.model_validate_json(
    (Path(__file__).parent / "fixtures/workflow/binding.json").read_bytes()
)
END = datetime(2100, 1, 1, tzinfo=UTC)


def approved(binding: RequestBinding) -> bool:
    """Stand in for a trusted in-memory workspace grant."""
    return binding.workspace == "demo"


def files(root: Path) -> dict[str, bytes]:
    """Read exact bytes, including hidden files and database journals."""
    return {
        str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*") if path.is_file()
    }


@settings(max_examples=12, deadline=None)
@example(["lost", "changed", "claim", "replay", "claim", "interrupt", "replay"])
@given(
    st.lists(
        st.sampled_from(["lost", "changed", "claim", "replay", "interrupt"]), min_size=1, max_size=9
    )
)
def test_c08(sequence: list[str]) -> None:
    """Compare every reopened selector with an independent one-job state model."""
    from ml_adapters import control
    from ml_adapters import workflow_ledger as ledger

    original = ledger._write

    @contextmanager
    def lost(path: Path, *, create: bool) -> Iterator[sqlite3.Connection]:
        """Drop the caller's reply only after a real transaction commit."""
        with original(path, create=create) as db:
            yield db
        raise TimeoutError

    with TemporaryDirectory() as folder:
        root = Path(folder)
        with patch.object(ledger, "_write", lost), pytest.raises(TimeoutError):
            control.bind_request(root, SEALED, authorize=approved)
        first = control.request_status(root, "demo", request_id="trial-1", authorize=approved)
        assert first.binding == SEALED and first.state == "queued" and first.generation == 0
        current = first
        expected = "queued"
        for operation in sequence:
            if operation == "lost":
                with patch.object(ledger, "_write", lost), pytest.raises(TimeoutError):
                    control.bind_request(root, SEALED, authorize=approved)
            elif operation == "replay":
                assert control.bind_request(root, SEALED, authorize=approved) == first
            elif operation == "changed":
                changed = SEALED.model_copy(update={"source": "e" * 64})
                with pytest.raises(ledger.RequestConflict, match="source") as error:
                    control.bind_request(root, changed, authorize=approved)
                assert changed.source not in str(error.value)
            elif operation == "claim":
                if expected == "queued":
                    current = control.claim_request(root, first, "worker", END, authorize=approved)
                    expected = "running"
                else:
                    with pytest.raises(ledger.StaleClaim):
                        control.claim_request(root, first, "second", END, authorize=approved)
            elif expected == "running":
                current = control.finish_request(
                    root, current, failure="INTERRUPTED", authorize=approved
                )
                expected = "interrupted"
            assert current.state == expected
            assert current.job_id == first.job_id
            assert current.generation == int(expected != "queued")
            before = files(root)
            assert (
                control.request_status(root, "demo", request_id="trial-1", authorize=approved)
                == current
            )
            assert (
                control.request_status(root, "demo", job_id=first.job_id, authorize=approved)
                == current
            )
            if expected != "queued":
                assert current.run_id and current.attempt_id
                assert (
                    control.request_status(root, "demo", run_id=current.run_id, authorize=approved)
                    == current
                )
                assert (
                    control.request_status(
                        root, "demo", attempt_id=current.attempt_id, authorize=approved
                    )
                    == current
                )
            assert files(root) == before
        with closing(connect_sqlite(root / "workflow.sqlite", read_only=True)) as db:
            assert db.execute("SELECT count(*) FROM workflow_requests").fetchone() == (1,)
            assert db.execute("SELECT count(*) FROM workflow_events").fetchone() == (
                {"queued": 1, "running": 2, "interrupted": 3}[expected],
            )


def test_claim_race_and_fenced_publication(tmp_path: Path) -> None:
    """Only one claimant can publish, with its current inventory and approval."""
    from ml_adapters import control
    from ml_adapters import workflow_ledger as ledger

    queued = control.bind_request(tmp_path, SEALED, authorize=approved)
    ready = Barrier(2)

    def claim(owner: str) -> ledger.RequestReceipt | None:
        """Race through separate SQLite connections after both observed the queue."""
        ready.wait(timeout=5)
        try:
            return control.claim_request(tmp_path, queued, owner, END, authorize=approved)
        except ledger.StaleClaim:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        (winner,) = [v for v in pool.map(claim, ("alice", "bob")) if v is not None]
    assert winner.run_id and winner.attempt_id
    inventory = ledger.ExecutionInventory(
        binding=SEALED.digest(),
        run_id=winner.run_id,
        attempt_id=winner.attempt_id,
        digest_sha256="9" * 64,
    )
    for field, value in (
        ("owner", "other"),
        ("generation", 2),
        ("generation", True),
        ("attempt_id", "wrong"),
        ("job_id", "other"),
    ):
        with pytest.raises(ledger.StaleClaim):
            control.finish_request(
                tmp_path,
                winner.model_copy(update={field: value}),
                inventory=inventory,
                authorize=approved,
            )
    for field, value in (("attempt_id", "wrong"), ("run_id", "wrong"), ("binding", "f" * 64)):
        with pytest.raises(ledger.StaleClaim):
            control.finish_request(
                tmp_path,
                winner,
                inventory=inventory.model_copy(update={field: value}),
                authorize=approved,
            )
    with patch.object(ledger, "_now", return_value=END), pytest.raises(ledger.StaleClaim):
        control.finish_request(tmp_path, winner, inventory=inventory, authorize=approved)
    with pytest.raises(PermissionError):
        control.finish_request(tmp_path, winner, inventory=inventory, authorize=lambda _: False)
    committed = control.finish_request(tmp_path, winner, inventory=inventory, authorize=approved)
    assert committed.state == "analysis_committed" and committed.inventory == inventory
    assert (
        control.request_status(tmp_path, "demo", job_id=winner.job_id, authorize=approved)
        == committed
    )
    with pytest.raises(ledger.StaleClaim):
        control.finish_request(tmp_path, winner, failure="EXECUTION_FAILED", authorize=approved)
    assert control.bind_request(tmp_path, SEALED, authorize=approved) == queued


def test_status_never_creates_or_migrates(tmp_path: Path) -> None:
    """A historical journal remains byte-identical. Missing and damaged reads fail closed."""
    from ml_adapters import control

    def status(root: Path) -> None:
        """Read by request ID only."""
        control.request_status(root, "demo", request_id="trial-1", authorize=approved)

    with pytest.raises(LookupError):
        status(tmp_path / "missing")
    assert not list(tmp_path.iterdir())
    old = tmp_path / "control.sqlite"
    with closing(connect_sqlite(old, wal=False)) as db, db:
        db.execute("CREATE TABLE prior(x INTEGER)")
        db.execute("PRAGMA user_version=4")
    before = files(tmp_path)
    with pytest.raises(LookupError):
        status(tmp_path)
    with pytest.raises(PermissionError):
        control.bind_request(tmp_path, SEALED, authorize=lambda _: False)
    assert files(tmp_path) == before
    queued = control.bind_request(tmp_path, SEALED, authorize=approved)
    assert files(tmp_path)["control.sqlite"] == before["control.sqlite"]
    with pytest.raises(PermissionError):
        control.request_status(tmp_path, "demo", job_id=queued.job_id, authorize=lambda _: False)
    with pytest.raises(LookupError):
        control.request_status(tmp_path, "different", request_id="trial-1", authorize=approved)
    with pytest.raises(ValueError):
        control.request_status(
            tmp_path, "demo", request_id="trial-1", job_id=queued.job_id, authorize=approved
        )
    store = tmp_path / "workflow.sqlite"
    with closing(connect_sqlite(store, wal=False)) as db, db:
        db.execute("UPDATE workflow_events SET payload='{}'")
    damaged = files(tmp_path)
    with pytest.raises(ValueError):
        status(tmp_path)
    with pytest.raises(ValueError):
        control.bind_request(tmp_path, SEALED, authorize=approved)
    assert files(tmp_path) == damaged
    store.write_bytes(b"")
    with pytest.raises(ValueError):
        control.bind_request(tmp_path, SEALED, authorize=approved)
    assert not store.read_bytes()


@pytest.mark.parametrize("failure", ["schema", "job", "event", "head"])
def test_atomic_acceptance(tmp_path: Path, failure: str) -> None:
    """Interrupt first creation, linkage, event and head writes before commit."""
    from ml_adapters import control

    if failure == "schema":
        with patch("os.link", side_effect=OSError), pytest.raises(OSError):
            control.bind_request(tmp_path, SEALED, authorize=approved)
        assert not list(tmp_path.iterdir())
    else:
        alternate = SEALED.model_copy(update={"request_id": "other"})
        prior = control.bind_request(tmp_path, alternate, authorize=approved)
        action = {
            "job": "INSERT ON workflow_requests",
            "event": "INSERT ON workflow_events",
            "head": "UPDATE ON workflow_requests",
        }[failure]
        with closing(connect_sqlite(tmp_path / "workflow.sqlite", wal=False)) as db, db:
            db.execute(
                f"CREATE TRIGGER injected AFTER {action} BEGIN SELECT RAISE(ABORT,'fault'); END"
            )
        with pytest.raises(sqlite3.Error):
            control.bind_request(tmp_path, SEALED, authorize=approved)
        with closing(connect_sqlite(tmp_path / "workflow.sqlite", wal=False)) as db, db:
            db.execute("DROP TRIGGER injected")
            assert db.execute("SELECT count(*) FROM workflow_events").fetchone() == (1,)
        assert (
            control.request_status(tmp_path, "demo", job_id=prior.job_id, authorize=approved)
            == prior
        )
    with pytest.raises(LookupError):
        control.request_status(tmp_path, "demo", request_id="trial-1", authorize=approved)
    result = control.bind_request(tmp_path, SEALED, authorize=approved)
    assert control.bind_request(tmp_path, SEALED, authorize=approved) == result


def test_foreground_and_authority(tmp_path: Path) -> None:
    """Bind only approved operations and verify the authorization again at commit."""
    from ml_adapters import control
    from ml_adapters import workflow_ledger as ledger

    with pytest.raises(ValueError, match="unsupported"):
        control.bind_request(
            tmp_path, SEALED.model_copy(update={"operation": "schedule"}), authorize=approved
        )
    assert not list(tmp_path.iterdir())
    request = SEALED.model_copy(update={"operation": "run"})
    running = control.bind_request(
        tmp_path, request, owner="one", lease_until=END, authorize=approved
    )
    assert running.state == "running" and running.run_id and running.attempt_id
    assert control.bind_request(tmp_path, request, authorize=approved) == running
    denied = iter((True, False))
    with pytest.raises(PermissionError):
        control.finish_request(
            tmp_path, running, failure="INTERRUPTED", authorize=lambda _: next(denied)
        )
    assert (
        control.request_status(tmp_path, "demo", job_id=running.job_id, authorize=approved)
        == running
    )
    with (
        patch.object(ledger, "_now", return_value=running.created_at.replace(year=2020)),
        pytest.raises(ledger.StaleClaim),
    ):
        control.finish_request(tmp_path, running, failure="INTERRUPTED", authorize=approved)
    failed = control.finish_request(
        tmp_path, running, failure="EXECUTION_FAILED", authorize=approved
    )
    assert failed.error == "EXECUTION_FAILED" and failed.state == "failed" and not failed.inventory


def test_full_identity_and_live_reader(tmp_path: Path) -> None:
    """Never accept under a changed binding or repair a missing link."""
    from ml_adapters import control
    from ml_adapters import workflow_ledger as ledger

    receipt = control.bind_request(tmp_path, SEALED, authorize=approved)
    for field in (
        "source",
        "snapshot",
        "output_scope",
        "provider",
        "runtime",
        "config",
        "execution",
        "cutoff",
        "operation",
    ):
        value: object = {"cutoff": END, "operation": "compare"}.get(field, "b" * 64)
        changed = SEALED.model_copy(update={field: value})
        with pytest.raises(ledger.RequestConflict, match=field):
            control.bind_request(tmp_path, changed, authorize=approved)
    store = tmp_path / "workflow.sqlite"
    with closing(connect_sqlite(store, wal=False)) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("UPDATE workflow_requests SET sequence=9")
        before = files(tmp_path)
        assert (
            control.request_status(tmp_path, "demo", request_id="trial-1", authorize=approved)
            == receipt
        )
        assert files(tmp_path) == before
        db.rollback()
        db.execute("PRAGMA foreign_keys=OFF")
        with db:
            db.execute("DELETE FROM workflow_requests")
    with pytest.raises(ValueError, match="inconsistent"):
        control.request_status(tmp_path, "demo", request_id="trial-1", authorize=approved)
    with pytest.raises(ValueError, match="inconsistent"):
        control.bind_request(tmp_path, SEALED, authorize=approved)


@pytest.mark.parametrize("stop", ["before", "after"])
def test_process_exit(tmp_path: Path, stop: str) -> None:
    """Kill a writer on both sides of acceptance. Reopen and submit an identical binding."""
    import subprocess
    import sys

    from ml_adapters import control

    worker = """
import os
import sys
from pathlib import Path
from ml_adapters import workflow_ledger as ledger
from ml_contracts.workflow import RequestBinding

original = ledger._append
def stopped(*args: object) -> ledger.RequestReceipt:
    '''Stop before SQLite commits the newly appended receipt.'''
    record = original(*args)
    if sys.argv[1] == "before":
        os._exit(73)
    return record

ledger._append = stopped
binding = RequestBinding.model_validate_json(sys.argv[2])
ledger.bind_request(Path.cwd(),binding,authorize=lambda _:True)
os._exit(74)
"""
    child = subprocess.run(
        [sys.executable, "-BI", "-c", worker, stop, SEALED.model_dump_json()],
        cwd=tmp_path,
        timeout=30,
        capture_output=True,
        env={"PATH": "/usr/bin:/bin"},
    )
    assert child.returncode == (73 if stop == "before" else 74), child.stderr
    if stop == "before":
        with pytest.raises((LookupError, sqlite3.OperationalError)):
            control.request_status(tmp_path, "demo", request_id="trial-1", authorize=approved)
    else:
        accepted = control.request_status(
            tmp_path, "demo", request_id="trial-1", authorize=approved
        )
        assert accepted == control.bind_request(tmp_path, SEALED, authorize=approved)
    queued = control.bind_request(tmp_path, SEALED, authorize=approved)
    assert queued == control.request_status(
        tmp_path, "demo", job_id=queued.job_id, authorize=approved
    )
