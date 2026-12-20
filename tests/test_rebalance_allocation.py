"""Compare like-for-like budgets and retain unfavorable sensitivities."""

from dataclasses import replace
from fractions import Fraction

import pytest
from examples.allocation.rebalance import perturb, rebalance, stress
from tests.test_joint_allocation import scenario


def test_two_moves_or_no_gain() -> None:
    s = scenario("S04")
    one = rebalance(replace(s, max_moves=1))
    two = rebalance(s)
    assert one.keep and two.keep
    assert one.rebuild.result.moves == 0 and one.rebuild.result.deviation == Fraction(3, 10)
    assert two.repair.result.moves == 0 and two.rebuild.result.moves == 2
    assert two.rebuild.diff.moves == ("B", "D") and two.rebuild.diff.moved_potential == 8
    assert two.rebuild.result.deviation == 0
    assert {p.diff.moves for p in two.frontier} == {(), ("B", "D")}
    assert two.rebuild.worst_loss == ("X", 6)
    assert two.rebuild.worst_load == ("X", Fraction(1))


def test_protection_and_infeasible_control() -> None:
    s = scenario("S02")
    blocked = rebalance(replace(s, max_moves=0))
    assert blocked.keep is None and not blocked.frontier
    assert blocked.rebuild.result.coverage.queue
    assert not blocked.rebuild.diff.moves
    assert rebalance(s).repair.diff.moves == ("B",)


def test_sensitivity_keeps_all_results() -> None:
    s = scenario("S04")
    shock = perturb(
        s,
        "restated",
        potential={"C": 1, "D": 3},
        control=s.part.control.model_copy(update={"scenario": "restated"}),
    )
    less = perturb(
        s,
        "absence",
        absence={"Y": 60},
        control=s.part.control.model_copy(update={"capacity": 180, "scenario": "absence"}),
    )
    results = stress(s, (shock, less))
    assert results[0].changed == ("C", "D")
    assert results[0].review.rebuild.diff.moves == ("B", "C")
    assert not results[1].review.frontier
    assert results[1].review.rebuild.result.coverage.queue
    with pytest.raises(ValueError):
        perturb(
            s,
            "bad",
            minutes={"A": 1},
            control=s.part.control.model_copy(update={"scenario": "bad"}),
        )
    with pytest.raises(ValueError):
        stress(s, (replace(s, max_moves=3),))
