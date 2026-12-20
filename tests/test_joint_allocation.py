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
