"""An exhausted search budget cannot certify a missing plan."""

from dataclasses import replace

import pytest
from examples.allocation.assign import assign
from examples.allocation.edges import build_edges
from examples.allocation.status import judge
from tests.test_edges_allocation import market, site


def test_interruptions() -> None:
    graph = build_edges(market(site("A"), site("B")))
    unseen = judge(graph, assign(graph, budget=0))
    assert (unseen.termination, unseen.validation) == ("stopped", "unverified")
    for n, state in ((1, "unverified"), (2, "complete")):
        status = judge(graph, assign(graph, budget=n))
        assert status.termination == "stopped" and status.validation == state
    assert judge(graph, assign(graph, method="repair")).termination == "heuristic"
    final = assign(graph)
    assert judge(graph, final).termination == "optimal"
    with pytest.raises(ValueError):
        judge(graph, replace(final, rows=(("A", "X"), ("B", "X"))))
    with pytest.raises(ValueError):
        judge(graph, replace(final, space=100))
    with pytest.raises(ValueError):
        judge(graph, replace(final, rows=(("A", "Y"), ("B", "X"))))


def test_overload() -> None:
    graph = build_edges(market(site("A"), site("B"), site("C")))
    partial = judge(graph, assign(graph, budget=6))
    assert partial.validation == "partial" and partial.termination == "stopped"
    final = judge(graph, assign(graph))
    assert final.termination == "infeasible" and final.validation == "partial"
    assert final.shortfall == 120 and final.queue_bound == 1
    assert final.coverage and final.coverage.covered == 2
    assert final.conflicts


def test_zero_demand_and_unknown_supply() -> None:
    part = market(site("A", minutes=0), capacity=0)
    graph = build_edges(part)
    assert assign(graph).rows == (("A", "X"),)
    assert judge(graph, assign(graph)).termination == "optimal"
    part = market(site("A"), capacity=0)
    missing = tuple(s.model_copy(update={"minutes": None}) for s in part.sellers)
    graph = build_edges(part.model_copy(update={"sellers": missing}))
    assert judge(graph, assign(graph)).shortfall is None
