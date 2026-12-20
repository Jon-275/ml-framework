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


def test_protected_window_and_reduced_headcount() -> None:
    from examples.allocation.units import build_units

    s = scenario("S04")
    guarded = s.part.model_copy(
        update={
            "accounts": tuple(
                a.model_copy(update={"protected": True}) if a.key == "B" else a
                for a in s.part.accounts
            )
        }
    )
    locked = replace(s, part=guarded, graph=build_units(guarded))
    assert rebalance(locked).rebuild.result.moves == 0
    vacancy = perturb(
        locked,
        "vacancy",
        eligible={"X": False},
        control=guarded.control.model_copy(update={"scenario": "vacancy", "capacity": 120}),
    )
    trial = stress(locked, (vacancy,))[0]
    assert not trial.review.keep and not trial.review.frontier
    assert "B" in trial.review.rebuild.result.coverage.queue
    with pytest.raises(ValueError):
        stress(locked, (vacancy, vacancy))
    with pytest.raises(ValueError):
        stress(locked, (replace(vacancy, max_moves=0),))


@pytest.mark.parametrize(("locked", "value"), [(True, 1), (True, None), (False, None)])
def test_partial_repair_keeps_protection_and_unknown_exposure(
    locked: bool, value: int | None
) -> None:
    from examples.allocation.units import build_units

    s = scenario("S10")
    first, second = s.part.accounts
    guarded = first.model_copy(update={"potential": value, "protected": locked})
    part = s.part.model_copy(
        update={
            "accounts": (guarded, second),
            "control": s.part.control.model_copy(update={"potential": 40 + (value or 0)}),
        }
    )
    only_x = tuple(rule.model_copy(update={"allowed": ("X",)}) for rule in s.rules)
    review = rebalance(replace(s, part=part, graph=build_units(part), rules=only_x))
    assert not review.frontier
    assert review.repair.result.rows == review.rebuild.result.rows == (("F", "X"), ("L", None))
