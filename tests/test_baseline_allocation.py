"""Replay the incumbent even after an eligibility change."""

import pytest
from examples.allocation.baseline import compare
from examples.allocation.inputs import Seller, freeze
from tests.test_inputs_allocation import CONTROL, TICK, A, B, metadata, rows
from tests.test_scope_allocation import NOW, scope


def test_ledger_replay() -> None:
    a, b, x, t = rows()
    y = Seller(**metadata("Y"), minutes=100, eligible=True)
    book = t.model_copy(update={"staff": ("X", "Y")})
    facts = (a, b, x, y, book)
    controls = (CONTROL.model_copy(update={"sellers": ("X", "Y"), "capacity": 170}),)
    part = freeze(scope(), facts, controls)[0]
    before, rule = compare(part)
    assert before.rows == ((A, "T", "X"), (B, None, None))
    assert rule.rows == ((A, "T", "Y"), (B, None, None))
    assert before.inputs == rule.inputs == part.digest()
    assert compare(freeze(scope(), facts[::-1], controls)[0]) == (before, rule)
    for update in ({"baseline": "v2"}, {"available": NOW + TICK}, {"wins": 9}):
        with pytest.raises(ValueError):
            freeze(scope(), (a.model_copy(update=update), *facts[1:]), controls)


def test_ineligible_prior() -> None:
    a, b, x, t = rows()
    part = freeze(
        scope(),
        (a, b, x.model_copy(update={"eligible": False}), t),
        (CONTROL.model_copy(update={"capacity": 0}),),
    )[0]
    before, rule = compare(part)
    assert before.rows[0][2] == "X" and rule.rows[0][2] is None
