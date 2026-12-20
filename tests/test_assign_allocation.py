"""Check the assignment optimum against an independent full Cartesian product."""

from examples.allocation.assign import assign
from examples.allocation.edges import build_edges
from examples.allocation.rules import Rule
from tests.test_edges_allocation import market, site
from tests.test_plan_oracle import enumerate_plans, load_case, validate
from tests.test_scope_allocation import END, NOW


def test_s10_avoidable_queue() -> None:
    lock = Rule(
        key="named",
        revision="one",
        owner="ops",
        layer="primary",
        priority=0,
        hard=True,
        accounts=("L",),
        allowed=("X",),
        start=NOW,
        end=END,
        available=NOW,
    )
    case = load_case("S10")
    expected = enumerate_plans(case)[0]
    for rows in (case.rows, case.rows[::-1]):
        f, locked = sorted(
            [
                site(k, owner, minutes).model_copy(update={"potential": value})
                for k, minutes, value, _, owner in rows
            ],
            key=lambda a: a.key,
        )
        graph = build_edges(market(locked, f), (lock,))
        assert assign(graph, method="retain").rows == (("F", "X"), ("L", None))
        for method in ("repair", "exact"):
            trial = assign(graph, method=method)
            assert trial.rows == expected.rows
            assert validate(case, trial.rows) == expected
            assert assign(graph, method=method, max_moves=0).rows == (("F", "X"), ("L", None))
        fixed = build_edges(market(f.model_copy(update={"protected": True}), locked), (lock,))
        assert assign(fixed).rows == (("F", "X"), ("L", None))


def test_group_and_canonical_ties() -> None:
    a, b = site("A", minutes=60), site("B", minutes=60)
    graph = build_edges(market(b, a))
    assert assign(graph).rows == (("A", "X"), ("B", "Y"))
    grouped = build_edges(market(*(i.model_copy(update={"group": "g"}) for i in (b, a))))
    assert assign(grouped).rows == (("A", "X"), ("B", "X"))


def test_parent_preference_and_missing_value() -> None:
    import pytest
    from examples.allocation.roles import account_for

    p = market(site("A"), site("B").model_copy(update={"parent": "A"}))
    for mode in ("fixed", "direct"):
        g = build_edges(
            p
            if mode == "fixed"
            else p.model_copy(
                update={"scope": p.scope.model_copy(update={"mode": "direct", "pool": ("X", "Y")})}
            )
        )
        assert assign(g).rows == (("A", None), ("B", None))
        with pytest.raises(ValueError, match="split group"):
            account_for(g, (("A", "X"), ("B", "Y")))
    rules = tuple(
        Rule(
            key=f"r{i}",
            revision="one",
            owner="planner",
            layer="primary",
            priority=i,
            hard=False,
            accounts=("A",),
            allowed=(x,),
            start=NOW,
            end=END,
            available=NOW,
        )
        for i, x in enumerate(("Y", "X", "X"))
    )
    assert assign(build_edges(market(site("A")), rules)).rows == (("A", "Y"),)
    g = build_edges(
        market(
            *(
                site(key).model_copy(update={"potential": v})
                for key, v in zip("ABC", (99, 1, None), strict=True)
            )
        )
    )
    assert dict(assign(g).rows or ())["A"] is not None
