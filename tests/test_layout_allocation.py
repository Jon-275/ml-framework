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


def test_partial_supply_and_stale_graph() -> None:
    part = snapshot("S03")
    graph = build_units(part, adjacency=adjacency("S03"))
    assert all(layout.gaps for layout in candidates(part, graph, pools("S03"), counts=(2,)))
    partial = candidates(part, graph, pools("S03"), counts=(2,), allow_partial=True)
    assert any(
        layout.accounts == {"A": "T0", "B": "T1", "C": "T1", "D": "T1"}
        and layout.staff == (("T0", "X"), ("T1", "Y"))
        for layout in partial
    )
    with pytest.raises(ValueError, match="stale graph"):
        candidates(snapshot("S02"), graph, pools("S02"), counts=(2,))


def test_missing_waiver_and_fixed_scope() -> None:
    part = snapshot("S05")
    graph = build_units(part, adjacency=adjacency("S05"))
    assert all(x.gaps for x in candidates(part, graph, pools("S05"), counts=(3,)))
    fixed = part.model_copy(update={"scope": part.scope.model_copy(update={"mode": "fixed"})})
    with pytest.raises(ValueError, match="locked"):
        candidates(fixed, graph, pools("S05"), counts=(3,))


def test_partial_isolated_unknown_is_queued() -> None:
    part = snapshot("S01")
    graph = build_units(part, adjacency=adjacency("S01"))
    attempts = candidates(part, graph, pools("S01"), counts=(2,), allow_partial=True)
    assert any(not x.gaps for x in attempts)
    assert all(x.unplaceable == ("C",) for x in attempts)
    assert all(x.gaps for x in candidates(part, graph, pools("S01"), counts=(2,)))
