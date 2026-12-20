"""Exercise publisher and receiver interruption, racing revisions and inverse authority."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event

import pytest
from examples.allocation.joint import search
from examples.allocation.plan import export
from examples.allocation.proposal import Receiver
from examples.allocation.units import build_units
from tests.test_joint_allocation import scenario


def test_s15_lost_reply_and_reverse(tmp_path: Path) -> None:
    s = scenario("S15")
    a = s.part.accounts[0].model_copy(update={"prior_territory": "T0"})
    part = s.part.model_copy(update={"accounts": (a,)})
    s = replace(s, part=part, graph=build_units(part))
    prior = replace(
        s, rules=(s.rules[0].model_copy(update={"allowed": ("X",), "revision": "prior"}),)
    )
    old = export(prior, search(prior).joint)
    data = export(s, search(s).joint)
    root = tmp_path / "client"
    client = Receiver(root)
    client.initialize(s, "lead", prior=(prior, old))
    initial = client.current()
    client.approve(s, data, "change", "lead")
    client.publish("change")
    with pytest.raises(InterruptedError):
        Receiver(root, interrupt("after-commit")).apply("change", "transfer", data)
    first = Receiver(root).apply("change", "transfer", data)
    assert first.version == 1 and client.current().owners == (("A", "T0", "Y"),)
    assert client.by_proposal("change") == first
    with pytest.raises(ValueError):
        client.prepare_inverse(s, "transfer", "undo", "lead")
    with pytest.raises(ValueError):
        client.prepare_inverse(prior, "transfer", "undo", "other")
    assert client.prepare_inverse(prior, "transfer", "undo", "lead") == old
    client.publish("undo")
    with pytest.raises(InterruptedError):
        Receiver(root, interrupt("after-generation")).apply("undo", "reverse", old)
    assert client.current().version == 1
    last = client.apply("undo", "reverse", old)
    assert last.inverse_of == "transfer" and last.version == 2
    assert client.current().owners == initial.owners
    assert Receiver(root).apply("change", "transfer", data) == first
    assert client.history() == (first, last)
    with pytest.raises(ValueError):
        client.prepare_inverse(prior, "transfer", "again", "lead")


def interrupt(event: str) -> Callable[[str], None]:
    def fail(point: str) -> None:
        if event == point:
            raise InterruptedError(point)

    return fail


@pytest.mark.parametrize(
    "step",
    [
        "before-approval",
        "after-approval",
        "before-stage",
        "after-stage",
        "before-publish",
        "after-publish",
        "before-generation",
        "after-generation",
        "before-receipt",
        "after-receipt",
        "before-audit",
        "after-audit",
        "after-commit",
    ],
)
def test_reopen_each_fault(tmp_path: Path, step: str) -> None:
    s = scenario("S15")
    data = export(s, search(s).joint)
    path = tmp_path / "client"
    broken = Receiver(path, interrupt(step))
    broken.initialize(s, "ops")
    with pytest.raises(InterruptedError):
        broken.approve(s, data, "p", "ops")
        broken.publish("p")
        broken.apply("p", "one", data)
    normal = Receiver(path)
    assert normal.current().version == int(step == "after-commit")
    if "approval" in step:
        normal.approve(s, data, "p", "ops")
    assert normal.publish("p").read_bytes() == data
    receipt = normal.apply("p", "one", data)
    assert normal.current().version == 1 and normal.history() == (receipt,)


def test_two_revisions_cannot_both_commit(tmp_path: Path) -> None:
    s = scenario("S04")
    trial = search(s)
    first = export(s, trial.joint)
    second = export(s, trial.sequential)
    path = tmp_path / "client"
    client = Receiver(path)
    client.initialize(s, "ops")
    for proposal, data in (("A", first), ("B", second)):
        client.approve(s, data, proposal, "ops")
        client.publish(proposal)

    held, attempt = Event(), Event()

    def pause(point: str) -> None:
        if point == "before-generation":
            held.set()
            assert attempt.wait(5)

    def writer() -> None:
        assert held.wait(5)
        attempt.set()
        with pytest.raises(ValueError, match="stale"):
            Receiver(path).apply("B", "two", second)

    with ThreadPoolExecutor(2) as pool:
        winner = pool.submit(Receiver(path, pause).apply, "A", "one", first)
        loser = pool.submit(writer)
        loser.result(timeout=10)
        assert client.history() == (winner.result(timeout=10),)
    assert client.receipt("two") is None


def test_corrupted_publication_stops_receiver(tmp_path: Path) -> None:
    s = scenario("S15")
    data = export(s, search(s).joint)
    client = Receiver(tmp_path / "client")
    client.initialize(s, "ops")
    client.approve(s, data, "p", "ops")
    published = client.publish("p")
    published.write_bytes(data[:-1])
    with pytest.raises(ValueError):
        client.publish("p")
    with pytest.raises(ValueError):
        client.apply("p", "one", data)
    assert client.current().version == 0 and not client.history()


@pytest.mark.parametrize("point", ["before-withdrawal", "after-withdrawal"])
def test_failed_override_keeps_earlier_approval(tmp_path: Path, point: str) -> None:
    s = scenario("S15")
    data = export(s, search(s).joint)
    root = tmp_path / "receiver"
    receiver = Receiver(root)
    receiver.initialize(s, "ops")
    receiver.approve(s, data, "original", "ops")
    with pytest.raises(InterruptedError):
        Receiver(root, interrupt(point)).override(s, data, "original", "fork", "ops")
    with pytest.raises(ValueError):
        receiver.publish("fork")
    receiver.publish("original")
    assert receiver.apply("original", "op", data).version == 1


@pytest.mark.parametrize(
    "stage", ["initialized", "before-prepare", "after-approval", "after-publish", "after-commit"]
)
@pytest.mark.parametrize("change", ["policy", "assignment", "missing"])
def test_initial_draft_identity_at_every_transition(
    tmp_path: Path, stage: str, change: str
) -> None:
    from contextlib import closing

    from examples.allocation.disruption import proposed
    from ml_contracts.sqlite import connect_sqlite

    s = scenario("S04")
    data = export(s, search(s).joint)
    client = Receiver(tmp_path / "receiver")
    client.initialize(s, "manager")
    initial = client.current()
    other = replace(s, max_moves=0)
    candidate = search(other).joint
    same_owners = export(other, candidate)
    assert proposed(candidate).rows == initial.owners
    altered = {"policy": same_owners, "assignment": data, "missing": None}[change]
    prior = None
    if stage != "initialized":
        client.approve(s, data, "forward", "manager")
        client.publish("forward")
        client.apply("forward", "one", data)
    if stage in ("after-approval", "after-publish", "after-commit"):
        prior = client.prepare_inverse(s, "one", "undo", "manager")
    if stage in ("after-publish", "after-commit"):
        client.publish("undo")
    if stage == "after-commit":
        assert prior is not None
        client.apply("undo", "two", prior)
    with closing(connect_sqlite(client.file)) as db, db:
        original = db.execute("SELECT draft FROM ledger WHERE generation=0").fetchone()[0]
        assert original and original != altered
        db.execute("UPDATE ledger SET draft=? WHERE generation=0", (altered,))
    reopened = Receiver(client.root)
    with pytest.raises(ValueError):
        if stage == "initialized":
            reopened.approve(s, data, "forward", "manager")
        elif stage == "before-prepare":
            reopened.prepare_inverse(other if change == "policy" else s, "one", "undo", "manager")
        elif stage == "after-approval":
            reopened.publish("undo")
        else:
            assert prior is not None
            reopened.apply("undo", "two", prior)
    for call in (reopened.current, reopened.history, lambda: reopened.receipt("one")):
        with pytest.raises(ValueError):
            call()
    with closing(connect_sqlite(client.file)) as db:
        expected = 0 if stage == "initialized" else 2 if stage == "after-commit" else 1
        assert db.execute("SELECT MAX(generation) FROM ledger").fetchone() == (expected,)


def test_missing_initial_draft_cannot_be_backfilled(tmp_path: Path) -> None:
    from contextlib import closing

    from ml_contracts.sqlite import connect_sqlite

    s = scenario("S04")
    incompatible = replace(s, rules=(s.rules[0].model_copy(update={"allowed": ("Y",)}),))
    client = Receiver(tmp_path / "receiver")
    client.initialize(incompatible, "lead")
    prior = replace(s, max_moves=0)
    old = export(prior, search(prior).joint)
    with closing(connect_sqlite(client.file)) as db, db:
        assert db.execute("SELECT draft FROM ledger").fetchone() == (None,)
        db.execute("UPDATE ledger SET draft=?", (old,))
    with pytest.raises(ValueError):
        client.current()


def test_inverse_payload_cannot_be_substituted_by_equivalent_owners(tmp_path: Path) -> None:
    from contextlib import closing

    from ml_contracts.sqlite import connect_sqlite

    s = scenario("S04")
    client = Receiver(tmp_path / "receiver")
    client.initialize(s, "lead")
    forward = export(s, search(s).joint)
    client.approve(s, forward, "change", "lead")
    client.publish("change")
    client.apply("change", "one", forward)
    original = client.prepare_inverse(s, "one", "undo", "lead")
    other = replace(s, max_moves=0)
    replacement = export(other, search(other).joint)
    assert original != replacement
    published = client.publish("undo")
    with closing(connect_sqlite(client.file)) as db, db:
        db.execute("UPDATE approvals SET draft=? WHERE proposal='undo'", (replacement,))
    published.write_bytes(replacement)
    with pytest.raises(ValueError):
        client.apply("undo", "two", replacement)
    assert client.current().version == 1


def test_later_predecessor_checked_after_inverse_approval(tmp_path: Path) -> None:
    from contextlib import closing
    from hashlib import sha256

    from ml_contracts.sqlite import connect_sqlite

    s = scenario("S04")
    client = Receiver(tmp_path / "receiver")
    client.initialize(s, "lead")
    forward = export(s, search(s).joint)
    client.approve(s, forward, "change", "lead")
    client.publish("change")
    client.apply("change", "one", forward)
    old = client.prepare_inverse(s, "one", "undo", "lead")
    client.publish("undo")
    client.apply("undo", "two", old)
    assert client.prepare_inverse(s, "two", "redo", "lead") == forward
    client.publish("redo")
    other = replace(s, max_moves=3)
    replacement = export(other, search(other).joint)
    assert replacement != forward
    digest = sha256(replacement).hexdigest()
    with closing(connect_sqlite(client.file)) as db, db:
        db.execute("UPDATE ledger SET draft=? WHERE generation=1", (replacement,))
        db.execute("UPDATE approvals SET draft=? WHERE proposal='change'", (replacement,))
        db.execute("UPDATE receipts SET digest=? WHERE operation='one'", (digest,))
        db.execute("UPDATE audit SET digest=? WHERE operation='one'", (digest,))
    with pytest.raises(ValueError):
        client.apply("redo", "three", forward)
    with pytest.raises(ValueError):
        client.history()


def test_approved_inverse_uses_exact_prior_draft(tmp_path: Path) -> None:
    s = scenario("S04")
    client = Receiver(tmp_path / "receiver")
    client.initialize(s, "lead")
    forward = export(s, search(s).joint)
    client.approve(s, forward, "change", "lead")
    client.publish("change")
    first = client.apply("change", "one", forward)

    # Inject a checked, same-owner draft at the approval boundary instead of the prior bytes.
    other = replace(s, max_moves=0)
    replacement = export(other, search(other).joint)
    with (
        pytest.raises(ValueError, match="inverse differs from predecessor"),
        client._transaction() as db,
    ):
        client._approve(db, other, replacement, "undo", "lead", "one")

    prior = client.prepare_inverse(s, "one", "undo", "lead")
    assert prior != replacement
    client.publish("undo")
    second = client.apply("undo", "two", prior)
    assert client.prepare_inverse(s, "two", "redo", "lead") == forward
    client.publish("redo")
    third = client.apply("redo", "three", forward)
    assert client.history() == (first, second, third)
    assert client.apply("undo", "two", prior) == second


def test_pre_binding_receiver_requires_new_directory(tmp_path: Path) -> None:
    from contextlib import closing

    from ml_contracts.sqlite import connect_sqlite

    client = Receiver(tmp_path / "receiver")
    client.initialize(scenario("S15"), "lead")
    with closing(connect_sqlite(client.file)) as db, db:
        db.execute("DROP TABLE bindings")
    with pytest.raises(ValueError, match="fresh simulation"):
        client.current()
