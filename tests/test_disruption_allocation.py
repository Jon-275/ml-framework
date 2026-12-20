"""Ownership changes are measured separately from boundary revisions."""

from dataclasses import replace
from fractions import Fraction

import pytest
from examples.allocation.disruption import Book, compare, incumbent, proposed
from examples.allocation.joint import search
from tests.test_joint_allocation import scenario


def test_rename_only() -> None:
    s = scenario("S14")
    before = incumbent(s.part)
    after = Book(s.part, (("A", "region-1", "X"), ("B", "region-2", "Y")))
    d = compare(before, after)
    assert not d.moves and not d.boundary_changes
    assert d.renamed == (("T0", "region-1"), ("T1", "region-2"))
    assert d.retained == 1 and d.hours == 0


def test_actual_move() -> None:
    s = scenario("S02")
    a, b, c, d = s.part.accounts
    b = b.model_copy(update={"transition": 7, "opened": b.observed})
    part = s.part.model_copy(update={"accounts": (a, b, c, d)})
    before = incumbent(part)
    after = Book(part, (("A", "T0", "X"), ("B", "T1", "Y"), ("C", "T1", "Y"), ("D", "T1", "Y")))
    diff = compare(before, after)
    assert diff.moves == diff.boundary_changes == diff.exposed == ("B",)
    assert (diff.hours, diff.moved_potential, diff.installed, diff.cost) == (Fraction(1), 20, 2, 7)
    assert diff.retained == Fraction(3, 4)
    assert diff.transfers == (("X", "Y", 60),)
    assert proposed(search(s).joint).rows == after.rows


def test_entrants_exits_and_queues() -> None:
    s = scenario("S10")
    before = incumbent(s.part)
    after = proposed(search(s).joint)
    diff = compare(before, after)
    assert diff.entries == ("L",) and diff.moves == ("F",)
    assert compare(after, before).exits == ("L",)
    assert compare(Book(s.part, (), ("F", "L")), after).retained is None
    with pytest.raises(ValueError):
        compare(before, replace(after, rows=after.rows * 2))


def test_hidden_omission_or_wrong_period_refused() -> None:
    from tests.test_inputs_allocation import MID

    s = scenario("S02")
    before = incumbent(s.part)
    after = proposed(search(s).joint)
    with pytest.raises(ValueError):
        compare(before, replace(after, rows=after.rows[1:]))
    changed = s.part.model_copy(update={"control": s.part.control.model_copy(update={"end": MID})})
    with pytest.raises(ValueError):
        compare(before, replace(after, part=changed))
