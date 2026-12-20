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
