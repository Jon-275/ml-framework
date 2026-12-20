"""Keep every restricted choice in the private ledger, suppress tiny summaries."""

from examples.allocation.joint import search
from examples.allocation.reasons import explain, summary
from tests.test_joint_allocation import scenario


def test_unavailable_despite_continuity() -> None:
    s = scenario("S02")
    choice = search(s).joint
    rows = explain(s, choice)
    b = rows[1]
    assert (b.account, b.old_book, b.book, b.old_owner, b.owner) == ("B", "T0", "T1", "X", "Y")
    assert b.rules == ("pool-B",) and b.remaining == 0
    assert b.alternatives == (("X", "rule"),)
    assert b.action == "transferred"
    assert summary(rows) == {"suppressed": 4}
    assert "pool-B" not in str(summary(rows))


def test_queue_and_exclusions() -> None:
    s = scenario("S13")
    details = explain(s, search(s).joint)
    assert {row.account: row.action for row in details} == {
        "A": "retained",
        "B": "queued",
        "H": "excluded",
    }
    assert details[1].alternatives == (("X", "rule"),)


def test_family_conflict_names_only_binding_obligations() -> None:
    from dataclasses import replace

    from examples.allocation.units import build_units

    s = scenario("S09")
    a, b, c = s.part.accounts
    part = s.part.model_copy(
        update={"accounts": (a, b.model_copy(update={"parent": "A", "protected": True}), c)}
    )
    s = replace(
        s,
        part=part,
        graph=build_units(part),
        rules=(s.rules[0].model_copy(update={"allowed": ("X",)}),),
    )
    details = explain(s, search(s).joint)
    assert (
        details[0].conflict
        == details[1].conflict
        == (("A", "pool-A", "planning"), ("B", "protected", "ops"))
    )
    assert not details[2].conflict
