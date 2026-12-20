"""Check paired sequential and joint trials against raw hand controls."""

import pytest
from examples.allocation.joint import Scenario, search
from examples.allocation.roles import Role
from examples.allocation.rules import Rule
from examples.allocation.units import build_units
from tests.test_plan_oracle import enumerate_plans, load_case, validate
from tests.test_scope_allocation import END, NOW
from tests.test_units_allocation import WAIVER, adjacency, snapshot


def scenario(label: str) -> Scenario:
    case = load_case(label)
    part = snapshot(label)
    graph = build_units(
        part,
        adjacency=adjacency(label) if case.edges else None,
        waivers=(WAIVER,) if case.remote else (),
    )
    rules = tuple(
        Rule(
            key="pool-" + k,
            revision="1",
            owner="planning",
            layer="primary",
            priority=0,
            hard=True,
            accounts=(k,),
            allowed=pool,
            available=NOW,
            start=NOW,
            end=END,
        )
        for k, _, _, pool, _ in case.rows
    )
    roles = tuple(Role(k, x, "specialist", minutes, NOW, END) for k, x, minutes in case.support)
    return Scenario(
        part, graph, (case.k,), rules=rules, max_moves=case.moves, roles=roles, credits=case.credits
    )


def test_simultaneous_coverage() -> None:
    joint = search(scenario("S02"))
    assert joint.sequential.coverage.queue
    assert joint.joint.rows == (("A", "X"), ("B", "Y"), ("C", "Y"), ("D", "Y"))
    assert joint.joint.layout.changes == ("B",)
    assert not joint.joint.coverage.queue
    assert search(scenario("S03")).joint.coverage.queue


@pytest.mark.parametrize("number", range(1, 17))
def test_all_scenarios(number: int) -> None:
    label = f"S{number:02}"
    case = load_case(label)
    expected = enumerate_plans(case)[0]
    study = search(scenario(label))
    best = validate(case, study.joint.rows)
    assert study.joint.peak == best.utilization
    assert study.joint.deviation == best.deviation
    assert best.complete == expected.complete
    assert len(best.queue) == len(expected.queue)
    assert dict(study.joint.coverage.loads) == dict.fromkeys(dict(case.supply), 0) | dict(
        best.minutes
    )
    if expected.complete:
        assert best.utilization == expected.utilization
        assert best.deviation == expected.deviation
    for r in (study.sequential, study.joint):
        assert len({x for _, x in r.layout.staff}) == len(r.layout.staff)


def test_share_one_scarce_seller() -> None:
    from dataclasses import replace

    s = scenario("S10")
    only_x = tuple(rule.model_copy(update={"allowed": ("X",)}) for rule in s.rules)
    blocked = search(replace(s, rules=only_x))
    assert not blocked.joint.complete and blocked.joint.coverage.covered == 1
    assert all(not r.complete for r in blocked.alternatives)
    assert blocked.examined == blocked.rejected + len(blocked.alternatives)


def test_policy_order_before_canonical_tie() -> None:
    from dataclasses import replace

    s = scenario("S12")
    low, high = s.rules
    # Favor Y on both sites. The second site's preference is stronger.
    low = low.model_copy(update={"allowed": ("Y",), "hard": False, "priority": 2})
    high = high.model_copy(update={"allowed": ("Y",), "hard": False, "priority": 1})
    for rules in ((low, high), (high, low)):
        chosen = search(replace(s, rules=rules)).joint
        assert chosen.rows == (("9007199254740992", "X"), ("9007199254740993", "Y"))


def test_continuity_control_and_unknown_queue() -> None:
    from dataclasses import replace

    s = scenario("S04")
    control = search(replace(s, continuity_first=True)).joint
    assert control.moves == 0 and search(s).joint.moves == 2
    first, second = scenario("S10").part.accounts
    s = scenario("S10")
    first = first.model_copy(update={"potential": None})
    adjusted = s.part.model_copy(
        update={
            "accounts": (first, second),
            "control": s.part.control.model_copy(update={"potential": 40}),
        }
    )
    x_only = tuple(rule.model_copy(update={"allowed": ("X",)}) for rule in s.rules)
    chosen = search(replace(s, part=adjusted, graph=build_units(adjusted), rules=x_only)).joint
    assert chosen.rows == (("F", "X"), ("L", None))


def test_exact_zero_seller_and_effort() -> None:
    from dataclasses import replace

    s = scenario("S12")
    part = s.part.model_copy(
        update={
            "accounts": tuple(a.model_copy(update={"minutes": 0}) for a in s.part.accounts),
            "sellers": tuple(a.model_copy(update={"minutes": 0}) for a in s.part.sellers),
            "control": s.part.control.model_copy(update={"capacity": 0, "demand": 0}),
        }
    )
    result = search(replace(s, part=part, graph=build_units(part))).joint
    assert result.complete and result.peak is None and result.deviation is None
