"""Compare every simultaneous staffing option with independent raw controls."""

import pytest
from examples.allocation.layout import candidates
from examples.allocation.units import build_units
from tests.test_plan_oracle import enumerate_plans, load_case
from tests.test_units_allocation import WAIVER, adjacency, snapshot


def pools(label: str) -> dict[str, tuple[str, ...]]:
    return {k: options for k, _, _, options, _ in load_case(label).rows}


def test_s02_keep_staffable_cut() -> None:
    part = snapshot("S02")
    graph = build_units(part, adjacency=adjacency("S02"))
    layouts = candidates(part, graph, pools("S02"), counts=(2,))
    assert layouts and all(x.provisional for x in layouts)
    assert all(x.gaps for x in layouts if x.accounts["A"] == x.accounts["B"])
    assert layouts[0].accounts == {"A": "T0", "B": "T1", "C": "T1", "D": "T1"}
    assert layouts[0].coverage == {"T0": ("X",), "T1": ("Y",)}
    assert layouts[0].changes == ("B",)


@pytest.mark.parametrize(
    "label", ["S02", "S03", "S04", "S05", "S06", "S08", "S09", "S10", "S12", "S13"]
)
def test_match_exact_staffed(label: str) -> None:
    case = load_case(label)
    part = snapshot(label)
    graph = build_units(
        part,
        adjacency=adjacency(label) if case.edges else None,
        waivers=(WAIVER,) if case.remote else (),
    )
    layouts = candidates(part, graph, pools(label), counts=(case.k,))
    staffed = {
        tuple(sorted((k, dict(x.staff)[t]) for k, t in x.accounts.items()))
        for x in layouts
        if not x.gaps
    }
    assert staffed == {
        tuple((k, s) for k, s in a.rows if s is not None)
        for a in enumerate_plans(case)
        if a.complete
    }


def test_range_and_locks() -> None:
    part = snapshot("S02")
    graph = build_units(part, adjacency=adjacency("S02"))
    layouts = candidates(part, graph, pools("S02"), counts=(1, 2), locked={"A": "T0"})
    assert {len(x.coverage) for x in layouts} == {1, 2}
    assert all(x.accounts["A"] == "T0" for x in layouts)
    with pytest.raises(ValueError):
        candidates(part, graph, {}, counts=(2,))
    with pytest.raises(ValueError):
        candidates(part, graph, pools("S02"), counts=(0,))
