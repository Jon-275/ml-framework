"""Keep primary ownership distinct from temporary service and compensated work."""

import pytest
from examples.allocation.edges import build_edges
from examples.allocation.roles import Role, account_for
from tests.test_edges_allocation import market, site
from tests.test_inputs_allocation import MID
from tests.test_scope_allocation import END, NOW


def test_shared_sites_and_vacancy() -> None:
    graph = build_edges(market(site("A", minutes=60), site("B", minutes=60)))
    roles = (Role("A", "Y", "specialist", 30, NOW, END), Role("B", "Y", "temporary", 30, NOW, END))
    rows = (("A", "X"), ("B", None))
    paid = (("A", "X", 8000), ("A", "Y", 2000))
    result = account_for(graph, rows, roles, paid)
    assert result.loads == (("X", 60), ("Y", 60))
    assert result.covered == 1 and result.queue == ("B",)
    assert result.credits == paid
    for bad in (paid + (("A", "X", 1),), (("A", "X", 10001),), (("B", "X", 10000),)):
        with pytest.raises(ValueError, match="credit"):
            account_for(graph, rows, roles, bad)
    for extra in (
        Role("B", "X", "temporary", 1, NOW, MID),
        Role("A", "X", "specialist", 1, NOW, END),
        Role("B", "Y", "temporary", 31, NOW, END),
    ):
        with pytest.raises(ValueError):
            account_for(graph, rows, roles + (extra,), paid)
    with pytest.raises(ValueError, match="capacity"):
        account_for(graph, rows, (Role("A", "Y", "specialist", 121, NOW, END),), ())


def test_transfer_boundary() -> None:
    graph = build_edges(market(site("A", minutes=60)))
    for start, end, primary in ((NOW, MID, "X"), (MID, END, "Y")):
        control = graph.part.control.model_copy(update={"start": start, "end": end})
        period = build_edges(graph.part.model_copy(update={"control": control}))
        service = (Role("A", "Y", "temporary", 20, NOW, MID),) if start == NOW else ()
        assert account_for(period, (("A", primary),), service, ()).covered == 1
        if primary == "Y":
            with pytest.raises(ValueError):
                account_for(period, (("A", "X"),), (Role("A", "Y", "temporary", 20, NOW, MID),), ())
