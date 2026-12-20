"""Only a separately approved and published proposal can advance ownership."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from examples.allocation.joint import search
from examples.allocation.plan import export
from examples.allocation.proposal import Receiver
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.test_joint_allocation import scenario


@settings(max_examples=8)
@given(
    st.lists(
        st.sampled_from(
            (
                "before-generation",
                "after-generation",
                "after-receipt",
                "after-audit",
                "after-commit",
                "retry",
            )
        ),
        min_size=1,
        max_size=6,
    )
)
def test_one_effect_under_faults(steps: list[str]) -> None:
    s = scenario("S15")
    data = export(s, search(s).joint)
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "sandbox"
        receiver = Receiver(root)
        receiver.initialize(s, "manager")
        receiver.approve(s, data, "change", "manager")
        receiver.publish("change")
        for event in steps:

            def stop(point: str, target: str = event) -> None:
                if point == target:
                    raise InterruptedError

            try:
                Receiver(root, stop).apply("change", "op", data)
            except InterruptedError:
                pass
            assert receiver.current().version == int(receiver.receipt("op") is not None)
        receipt = receiver.apply("change", "op", data)
        assert receipt.version == receiver.current().version == 1
        assert receiver.current().owners == (("A", "T0", "Y"),)
        assert receiver.history() == (receipt,)


def test_approval_binds_diff_and_owner(tmp_path: Path) -> None:
    s = scenario("S04")
    study = search(s)
    data = export(s, study.joint)
    alternative = export(s, study.sequential)
    receiver = Receiver(tmp_path / "receiver")
    receiver.initialize(s, "manager")
    with pytest.raises(ValueError):
        receiver.approve(s, data, "p", "impostor")
    receiver.approve(s, data, "p", "manager")
    with pytest.raises(ValueError):
        receiver.approve(s, alternative, "p", "manager")
    with pytest.raises(ValueError):
        receiver.approve(replace(s, max_moves=0), data, "override", "manager")
    with pytest.raises(ValueError):
        receiver.apply("p", "first", data)
    receiver.publish("p")
    with pytest.raises(ValueError):
        receiver.apply("p", "first", alternative)
    assert receiver.current().version == 0
    saved = receiver.apply("p", "first", data)
    assert receiver.apply("p", "first", data) == saved
    with pytest.raises(ValueError):
        receiver.apply("p", "first", alternative)
    with pytest.raises(ValueError):
        receiver.approve(s, data, "stale", "manager")
    with pytest.raises(ValueError):
        receiver.apply("p", "second", data)


def test_override_revokes_old_authority(tmp_path: Path) -> None:
    s = scenario("S04")
    study = search(s)
    data = export(s, study.joint)
    other = export(s, study.sequential)
    client = Receiver(tmp_path / "receiver")
    client.initialize(s, "manager")
    client.approve(s, data, "first", "manager")
    client.publish("first")
    with pytest.raises(ValueError):
        client.override(s, other, "first", "override", "untrusted")
    client.override(s, other, "first", "override", "manager")
    with pytest.raises(ValueError):
        client.apply("first", "op", data)
    with pytest.raises(ValueError):
        client.publish("first")
    client.publish("override")
    assert client.apply("override", "new", other).version == 1


def test_changed_owner_without_a_new_version_stops_apply(tmp_path: Path) -> None:
    from contextlib import closing

    from ml_contracts.sqlite import connect_sqlite

    s = scenario("S04")
    data = export(s, search(s).joint)
    client = Receiver(tmp_path / "client")
    client.initialize(s, "manager")
    client.approve(s, data, "first", "manager")
    client.publish("first")
    with closing(connect_sqlite(client.file)) as db, db:
        db.execute("UPDATE ledger SET owners=? WHERE generation=0", (b"[]",))
    with pytest.raises(ValueError):
        client.apply("first", "op", data)
    with pytest.raises(ValueError, match="inconsistent history"):
        client.receipt("op")
    with closing(connect_sqlite(client.file)) as db:
        assert db.execute("SELECT COUNT(*) FROM receipts").fetchone() == (0,)


def test_inconsistent_audit_cannot_confirm_receipt(tmp_path: Path) -> None:
    from contextlib import closing

    from ml_contracts.sqlite import connect_sqlite

    s = scenario("S15")
    data = export(s, search(s).joint)
    client = Receiver(tmp_path / "client")
    client.initialize(s, "manager")
    client.approve(s, data, "first", "manager")
    client.publish("first")
    client.apply("first", "op", data)
    with closing(connect_sqlite(client.file)) as db, db:
        db.execute("UPDATE audit SET authority='wrong' WHERE operation='op'")
    with pytest.raises(ValueError):
        client.apply("first", "op", data)
    with pytest.raises(ValueError):
        client.history()


def test_partial_refused(tmp_path: Path) -> None:
    s = scenario("S03")
    data = export(s, search(s).joint)
    client = Receiver(tmp_path / "client")
    client.initialize(s, "manager")
    with pytest.raises(ValueError, match="partial"):
        client.approve(s, data, "first", "manager")
    assert client.current().version == 0


@pytest.mark.parametrize(
    "change",
    ["UPDATE ledger SET revision='other' WHERE generation=0", "UPDATE policy SET boundary=X'00'"],
)
def test_approved_generation_is_insufficient(tmp_path: Path, change: str) -> None:
    import sqlite3
    from contextlib import closing

    s = scenario("S04")
    data = export(s, search(s).joint)
    receiver = Receiver(tmp_path / "sandbox")
    receiver.initialize(s, "manager")
    receiver.approve(s, data, "change", "manager")
    receiver.publish("change")
    with closing(sqlite3.connect(receiver.file)) as db, db:
        db.execute(change)
    with pytest.raises(ValueError, match="inconsistent history"):
        receiver.apply("change", "op", data)
    with pytest.raises(ValueError, match="inconsistent history"):
        receiver.current()
    with closing(sqlite3.connect(receiver.file)) as db:
        assert db.execute("SELECT COUNT(*) FROM receipts").fetchone() == (0,)
        assert db.execute("SELECT MAX(generation) FROM ledger").fetchone() == (0,)


def test_replay_checks_predecessor_revision(tmp_path: Path) -> None:
    import sqlite3
    from contextlib import closing

    s = scenario("S04")
    data = export(s, search(s).joint)
    receiver = Receiver(tmp_path / "sandbox")
    receiver.initialize(s, "manager")
    receiver.approve(s, data, "change", "manager")
    receiver.publish("change")
    receiver.apply("change", "op", data)
    with closing(sqlite3.connect(receiver.file)) as db, db:
        db.execute("UPDATE ledger SET revision='other' WHERE generation=0")
    with pytest.raises(ValueError, match="inconsistent history"):
        receiver.receipt("op")


def test_approved_target_must_match_draft(tmp_path: Path) -> None:
    from contextlib import closing

    from ml_contracts.sqlite import connect_sqlite

    s = scenario("S04")
    data = export(s, search(s).joint)
    receiver = Receiver(tmp_path / "sandbox")
    receiver.initialize(s, "manager")
    initial = receiver.current()
    receiver.approve(s, data, "change", "manager")
    receiver.publish("change")
    with closing(connect_sqlite(receiver.file)) as db, db:
        db.execute("UPDATE approvals SET target=before")
    with pytest.raises(ValueError, match="stale approval"):
        receiver.apply("change", "op", data)
    assert receiver.current() == initial and receiver.history() == ()
    assert receiver.receipt("op") is None


def test_matching_wrong_owner_copies_cannot_confirm_a_replay(tmp_path: Path) -> None:
    from contextlib import closing

    from ml_contracts.sqlite import connect_sqlite

    s = scenario("S04")
    data = export(s, search(s).joint)
    receiver = Receiver(tmp_path / "sandbox")
    receiver.initialize(s, "manager")
    receiver.approve(s, data, "change", "manager")
    receiver.publish("change")
    receiver.apply("change", "op", data)
    with closing(connect_sqlite(receiver.file)) as db, db:
        db.execute("UPDATE approvals SET target=before")
        db.execute("UPDATE ledger SET owners=(SELECT before FROM approvals) WHERE generation=1")
    for call in (receiver.history, receiver.current, lambda: receiver.apply("change", "op", data)):
        with pytest.raises(ValueError, match="inconsistent history"):
            call()


@pytest.mark.parametrize("table", ["approvals", "superseded", "ledger", "receipts", "audit"])
def test_silent_loss_aborts(tmp_path: Path, table: str) -> None:
    from contextlib import closing

    from ml_contracts.sqlite import connect_sqlite

    s = scenario("S15")
    data = export(s, search(s).joint)
    receiver = Receiver(tmp_path / "sandbox")
    receiver.initialize(s, "manager")
    initial = receiver.current()
    if table != "approvals":
        receiver.approve(s, data, "change", "manager")
        receiver.publish("change")
    with closing(connect_sqlite(receiver.file)) as db, db:
        db.execute(
            f"CREATE TRIGGER dropped BEFORE INSERT ON {table} BEGIN SELECT RAISE(IGNORE); END"
        )
    with pytest.raises(ValueError):
        if table == "approvals":
            receiver.approve(s, data, "change", "manager")
        elif table == "superseded":
            receiver.override(s, data, "change", "new", "manager")
        else:
            receiver.apply("change", "op", data)
    assert receiver.current() == initial and receiver.history() == ()
    with closing(connect_sqlite(receiver.file)) as db, db:
        assert db.execute("SELECT COUNT(*) FROM audit").fetchone() == (0,)
        assert db.execute("SELECT COUNT(*) FROM receipts").fetchone() == (0,)
        assert db.execute("SELECT COUNT(*) FROM approvals").fetchone() == (
            int(table != "approvals"),
        )


@pytest.mark.parametrize(
    "damage",
    [
        "DELETE FROM ledger WHERE generation=1",
        "DELETE FROM audit WHERE operation='one'",
        "DELETE FROM receipts WHERE operation='one'",
        "INSERT INTO audit VALUES ('orphan','bad','manager',1)",
    ],
)
def test_contiguous_history_required_for_inverse(tmp_path: Path, damage: str) -> None:
    from contextlib import closing

    from ml_contracts.sqlite import connect_sqlite

    s = scenario("S04")
    data = export(s, search(s).joint)
    receiver = Receiver(tmp_path / "sandbox")
    receiver.initialize(s, "manager")
    receiver.approve(s, data, "change", "manager")
    receiver.publish("change")
    receiver.apply("change", "one", data)
    prior = receiver.prepare_inverse(s, "one", "undo", "manager")
    receiver.publish("undo")
    with closing(connect_sqlite(receiver.file)) as db, db:
        db.execute(damage)
    with pytest.raises(ValueError):
        receiver.current()
    with pytest.raises(ValueError):
        receiver.history()
    with pytest.raises(ValueError):
        receiver.apply("undo", "two", prior)
    with closing(connect_sqlite(receiver.file)) as db, db:
        assert db.execute("SELECT 1 FROM ledger WHERE generation=2").fetchone() is None


def test_verify_prior_generation_even_after_new_commit(tmp_path: Path) -> None:
    from contextlib import closing

    from ml_contracts.sqlite import connect_sqlite

    s = scenario("S04")
    data = export(s, search(s).joint)
    receiver = Receiver(tmp_path / "sandbox")
    receiver.initialize(s, "manager")
    receiver.approve(s, data, "change", "manager")
    receiver.publish("change")
    receiver.apply("change", "one", data)
    prior = receiver.prepare_inverse(s, "one", "undo", "manager")
    receiver.publish("undo")
    receiver.apply("undo", "two", prior)
    with closing(connect_sqlite(receiver.file)) as db, db:
        db.execute("DELETE FROM audit WHERE operation='one'")
    with pytest.raises(ValueError):
        receiver.current()
    with pytest.raises(ValueError):
        receiver.apply("undo", "two", prior)
