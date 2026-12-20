"""A hard rule is independent of a site's commercial rank."""

from examples.allocation.edges import build_edges
from examples.allocation.inputs import Account, Control, Seller, Slice, Territory, freeze
from tests.test_inputs_allocation import metadata
from tests.test_scope_allocation import END, NOW, scope


def market(*accounts: Account, capacity: int = 120) -> Slice:
    sellers = tuple(
        Seller(**metadata(key), minutes=capacity, eligible=True, skills=(key,), regions=("US",))
        for key in ("X", "Y")
    )
    book = Territory(**metadata("T"), bucket="US", staff=("Y", "X"))
    control = Control(
        start=NOW,
        end=END,
        accounts=tuple(a.key for a in accounts),
        sellers=("X", "Y"),
        territories=("T",),
        installed=0,
        potential=sum(a.potential for a in accounts if a.potential is not None),
        demand=sum(a.minutes for a in accounts if a.minutes is not None),
        capacity=capacity * 2,
    )
    return freeze(
        scope().model_copy(update={"mode": "fixed"}), (*accounts, *sellers, book), (control,)
    )[0]


def site(key: str, owner: str | None = None, minutes: int = 120) -> Account:
    return Account(
        **metadata(key),
        minutes=minutes,
        potential=1,
        installed=0,
        prior_owner=owner,
        prior_territory="T",
        baseline="v1",
        geography="US",
    )


def test_sparse_edge_census() -> None:
    part = market(
        site("F", "X"),
        site("L").model_copy(update={"language": "X", "potential": 0}),
        site("H").model_copy(update={"status": "house"}),
        site("U").model_copy(update={"language": "Z"}),
    )
    graph = build_edges(part, require=("language",))
    assert graph.allowed == {"F": (), "L": ("X",), "U": (), "H": ()}
    assert graph.excluded == ("H",)
    assert graph.rejected["F"] == {"missing-language": 2}
    assert graph.rejected["U"] == {"language": 2}
    for a in part.accounts:
        expected = tuple(
            s.key for s in part.sellers if a.language in s.skills and a.status != "house"
        )
        assert graph.allowed[a.key] == expected
        assert len(expected) + sum(graph.rejected[a.key].values()) == 2
    assert build_edges(part).allowed["F"] == ("X", "Y")
