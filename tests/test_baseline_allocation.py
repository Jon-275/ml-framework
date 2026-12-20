"""Replay the incumbent even after an eligibility change."""

import pytest
from examples.allocation.baseline import compare
from examples.allocation.inputs import Seller, Variant, freeze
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


def test_reloaded_views_and_fixed_queue() -> None:
    a, b, x, t = rows()
    fixed = scope().model_copy(update={"mode": "fixed"})
    a = a.model_copy(update={"low": 5, "high": 11, "protected": True})
    b = b.model_copy(update={"baseline": "v1", "prior_territory": "T"})
    part = freeze(fixed, (a, b, x, t), (CONTROL,))[0]
    restored = type(part).model_validate_json(part.model_dump_json())
    assert compare(restored) == compare(part)
    assert compare(part)[1].rows[1] == (B, "T", None)
    estimates: tuple[tuple[Variant, int | None], ...] = (
        ("none", None),
        ("low", 5),
        ("central", 9),
        ("high", 11),
    )
    for variant, total in estimates:
        measure = compare(restored, variant=variant)[1]
        assert measure.values == ((A, total), (B, None))
        assert measure.rows == compare(part)[1].rows
