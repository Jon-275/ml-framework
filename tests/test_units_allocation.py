"""Exemptions concern named sites, never implicit shortcuts between neighbors."""


import pytest
from examples.allocation.inputs import Account, Control, Seller, Slice, Territory, freeze
from examples.allocation.units import Adjacency, Remote, build_units
from tests.test_inputs_allocation import TICK, metadata
from tests.test_plan_oracle import load_case
from tests.test_scope_allocation import END, NOW, scope


def snapshot(label: str) -> Slice:
    case = load_case(label)
    books = tuple("T" + str(i) for i in range(case.k))
    accounts = tuple(
        Account(
            **metadata(k),
            minutes=m,
            potential=v,
            installed=2,
            geography="region",
            group=next((g[0] for g in case.groups if k in g), None),
            prior_owner=old if old in dict(case.supply) else None,
            prior_territory="T" + str(ord(old) - ord("X"))
            if old in ("X", "Y") and case.k == 2
            else None,
            baseline="v1",
        )
        for k, m, v, _, old in case.rows
    )
    people = tuple(Seller(**metadata(x), minutes=m, eligible=True) for x, m in case.supply)
    boundaries = tuple(Territory(**metadata(k), bucket="region") for k in books)
    c = Control(
        start=NOW,
        end=END,
        accounts=tuple(r.key for r in accounts),
        sellers=tuple(x.key for x in people),
        territories=books,
        installed=2 * len(accounts),
        potential=case.control[2],
        demand=case.control[1],
        capacity=sum(dict(case.supply).values()),
    )
    return freeze(
        scope().model_copy(update={"excluded": case.excluded}),
        (*accounts, *people, *boundaries),
        (c,),
    )[0]


def adjacency(label: str) -> Adjacency:
    return Adjacency(
        start=NOW,
        end=END,
        available=NOW,
        source="synthetic",
        revision="v1",
        edges=load_case(label).edges or (),
    )


WAIVER = Remote(
    start=NOW,
    end=END,
    decision="plan1",
    account="D",
    rule="national",
    revision="1",
    available=NOW,
    approved_by="ops",
    reason="remote",
)


def test_island() -> None:
    part = snapshot("S05")
    graph = build_units(part, adjacency=adjacency("S05"))
    assert graph.components(("C", "D")) == (("C",), ("D",))
    authorized = build_units(part, adjacency=adjacency("S05"), waivers=(WAIVER,))
    assert authorized.remote == ("D",) and authorized.components(("C", "D")) == (("C",),)
    assert sum(len(u.accounts) for u in authorized.units) == 4
    for update in ({"approved_by": "other"}, {"available": NOW + TICK}, {"decision": "plan2"}):
        with pytest.raises(ValueError):
            build_units(
                part, adjacency=adjacency("S05"), waivers=(WAIVER.model_copy(update=update),)
            )


def test_indivisible_and_excluded() -> None:
    graph = build_units(snapshot("S11"))
    assert len(graph.units) == 1 and graph.units[0].minutes == 120
    assert build_units(snapshot("S13")).excluded == ("H",)
    assert len(build_units(snapshot("S02"), by=("geography",)).units) == 1
