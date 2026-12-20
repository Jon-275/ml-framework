"""Independent one-period controls. A used seller identifies one staffed book.

Rows are (site, minutes, potential, eligible pool, prior owner). Every plan
lists every site once, including excluded and queued sites with no owner.
"""

from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import permutations, product
from pathlib import Path
from typing import Annotated, Self

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    TypeAdapter,
    model_validator,
)

Key = Annotated[str, Field(pattern=r"^\S+$")]
type Raw = tuple[Key, NonNegativeInt, NonNegativeInt | None, tuple[Key, ...], Key | None]
type Rows = tuple[tuple[str, str | None], ...]


class Case(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", hide_input_in_errors=True)
    k: PositiveInt
    rows: tuple[Raw, ...]
    supply: tuple[tuple[Key, NonNegativeInt], ...]
    control: tuple[NonNegativeInt, NonNegativeInt, NonNegativeInt]
    moves: NonNegativeInt | None = None
    edges: tuple[tuple[Key, Key], ...] | None = None
    remote: tuple[Key, ...] = ()
    excluded: tuple[Key, ...] = ()
    groups: tuple[tuple[Key, ...], ...] = ()
    support: tuple[tuple[Key, Key, PositiveInt], ...] = ()
    credits: tuple[tuple[Key, Key, PositiveInt], ...] = ()

    @model_validator(mode="after")
    def reconcile(self) -> Self:
        ids = {r[0] for r in self.rows}
        sellers = dict(self.supply)
        if len(ids) != len(self.rows) or len(sellers) != len(self.supply) or self.k > len(sellers):
            raise ValueError("ambiguous roster or K")
        if (
            len(ids),
            sum(r[1] for r in self.rows),
            sum(r[2] for r in self.rows if r[2] is not None),
        ) != self.control:
            raise ValueError("wrong input controls")
        for group in (*self.groups, *(self.edges or ()), self.remote, self.excluded):
            if set(group) - ids or len(set(group)) != len(group):
                raise ValueError("bad site references")
        for _, _, _, pool, _ in self.rows:
            if set(pool) - sellers.keys() or len(set(pool)) != len(pool):
                raise ValueError("bad eligibility")
        for roles in (self.support, self.credits):
            if len({(k, x) for k, x, _ in roles}) != len(roles) or any(
                k not in ids or x not in sellers or k in self.excluded for k, x, _ in roles
            ):
                raise ValueError("bad role")
        credit: Counter[str] = Counter()
        for k, _, bp in self.credits:
            credit[k] += bp
        if any(total != 10000 for total in credit.values()):
            raise ValueError("credit mismatch")
        return self


def load_case(label: str) -> Case:
    path = Path(__file__).with_name("fixtures") / "planning.json"
    return TypeAdapter(dict[str, Case]).validate_json(path.read_bytes())[label]


@dataclass(frozen=True)
class Audit:
    rows: Rows
    queue: tuple[str, ...]
    excluded: tuple[str, ...]
    missing: tuple[str, ...]
    uncovered: int
    minutes: tuple[tuple[str, int], ...]
    potential: tuple[tuple[str, int], ...]
    utilization: Fraction | None
    deviation: Fraction | None
    moves: int
    vacant: int

    @property
    def complete(self) -> bool:
        return not self.queue and not self.vacant


def validate(case: Case, rows: Rows) -> Audit:
    """Rebuild exact book totals and violations directly from the raw export."""
    owner = dict(rows)
    if len(owner) != len(rows) or set(owner) != {r[0] for r in case.rows}:
        raise ValueError("wrong roster")
    if any(owner[k] is not None for k in case.excluded):
        raise ValueError("excluded")
    if any(len({owner[k] for k in group}) > 1 for group in case.groups):
        raise ValueError("split group")
    limit = dict(case.supply)
    loads: Counter[str] = Counter()
    value: Counter[str] = Counter()
    moves = uncovered = 0
    queue = []
    missing = []
    for k, m, v, pool, old in case.rows:
        if k in case.excluded:
            continue
        x = owner[k]
        if v is None:
            missing.append(k)
        if x is None:
            queue.append(k)
            if v is not None:
                uncovered += v
            continue
        if x not in pool:
            raise ValueError("ineligible")
        moves += int(old is not None and old != x)
        loads[x] += m
        if v is not None:
            value[x] += v
    staffed = set(loads)
    if len(staffed) > case.k or case.moves is not None and moves > case.moves:
        raise ValueError("book or movement limit")
    for site, seller, m in case.support:
        if owner[site] == seller:
            raise ValueError("duplicate service role")
        loads[seller] += m
    for site, seller, _ in case.credits:
        if owner[site] != seller and not any((site, seller) == (k, x) for k, x, _ in case.support):
            raise ValueError("credit without service")
    if any(m > limit[x] for x, m in loads.items()):
        raise ValueError("overload")
    if case.edges is not None:
        for seller in staffed:
            members = {k for k, x in rows if x == seller} - set(case.remote)
            reached = set(sorted(members)[:1])
            while True:
                expanded = reached | {
                    k for e in case.edges if reached.intersection(e) for k in e if k in members
                }
                if reached == expanded:
                    break
                reached = expanded
            if reached != members:
                raise ValueError("disconnected")
    utilization = max((Fraction(m, limit[x]) for x, m in loads.items() if limit[x]), default=None)
    total = sum(value.values())
    available = sum(limit[x] for x in staffed)
    deviation = (
        max(abs(Fraction(value[x], total) - Fraction(limit[x], available)) for x in staffed)
        if total and available and not missing
        else None
    )
    return Audit(
        tuple(sorted(rows)),
        tuple(sorted(queue)),
        tuple(sorted(case.excluded)),
        tuple(sorted(missing)),
        uncovered,
        tuple(sorted(loads.items())),
        tuple(sorted(value.items())),
        utilization,
        deviation,
        moves,
        case.k - len(staffed),
    )


def _order(a: Audit) -> tuple[object, ...]:
    return (
        not a.complete,
        len(a.queue),
        a.uncovered,
        a.vacant,
        (a.utilization is None, a.utilization),
        (a.deviation is None, a.deviation),
        a.moves,
        tuple((k, x or "") for k, x in a.rows),
    )


def enumerate_plans(case: Case) -> tuple[Audit, ...]:
    """Try the full Cartesian product, including illegal pairs and queued alternatives."""
    sellers = tuple(x for x, _ in case.supply)
    if (1 + len(sellers)) ** len(case.rows) > 100000:
        raise ValueError("tiny cases only")
    accepted = []
    for picks in product((*sellers, None), repeat=len(case.rows)):
        try:
            accepted.append(
                validate(case, tuple((r[0], x) for r, x in zip(case.rows, picks, strict=True)))
            )
        except ValueError:
            continue
    return tuple(sorted(accepted, key=_order))


def test_balanced_cannot_be_staffed() -> None:
    case = load_case("S02")
    for left, right in (("X", "Y"), ("Y", "X")):
        with pytest.raises(ValueError, match="ineligible"):
            validate(case, tuple((k, left if k in "AB" else right) for k in "ABCD"))


@pytest.mark.parametrize(
    "number,count", [*enumerate((0, 1, 0, 3, 1, 0, 0, 0, 6, 1, 1, 2, 0, 1, 1, 5), 1)]
)
def test_exhaustive_counts_and_reversal(number: int, count: int) -> None:
    case = load_case(f"S{number:02}")
    expected = enumerate_plans(case)
    assert sum(a.complete for a in expected) == count
    assert expected == enumerate_plans(
        Case.model_validate(
            case.model_dump()
            | {
                "rows": case.rows[::-1],
                "supply": case.supply[::-1],
                "edges": case.edges[::-1] if case.edges else case.edges,
            }
        )
    )
    for a in expected:
        assert a == validate(case, a.rows[::-1])
        covered = {k for k, x in a.rows if x is not None}
        assert len(covered) + len(a.queue) + len(a.excluded) == case.control[0]
        assert sum(dict(a.minutes).values()) == sum(
            m for k, m, *_ in case.rows if k in covered
        ) + sum(m for _, _, m in case.support)
        assert sum(dict(a.potential).values()) + a.uncovered == sum(
            v for k, _, v, *_ in case.rows if k not in a.excluded and v is not None
        )


def test_chain_in_all_orders() -> None:
    case = load_case("S02")
    for rows in permutations(case.rows):
        for edges in permutations(case.edges or ()):
            plans = enumerate_plans(
                Case.model_validate(case.model_dump() | {"rows": rows, "edges": edges})
            )
            assert sum(a.complete for a in plans) == 1
            best = plans[0]
            assert best.rows == (("A", "X"), ("B", "Y"), ("C", "Y"), ("D", "Y"))
            assert best.moves == 1 and best.potential == (("X", 30), ("Y", 70))
            assert best.minutes == (("X", 60), ("Y", 180))
    assert len(enumerate_plans(load_case("S03"))[0].queue) == 1


def test_moves_and_locks() -> None:
    case = load_case("S04")
    complete = [a for a in enumerate_plans(case) if a.complete]
    assert [(a.moves, dict(a.potential)["X"]) for a in complete] == [(2, 10), (2, 12), (0, 16)]
    assert enumerate_plans(Case.model_validate(case.model_dump() | {"moves": 1}))[0] == complete[-1]
    assert enumerate_plans(load_case("S10"))[0].rows == (("F", "Y"), ("L", "X"))
    assert not enumerate_plans(Case.model_validate(load_case("S10").model_dump() | {"moves": 0}))[
        0
    ].complete
    assert enumerate_plans(load_case("S09"))[0].deviation == Fraction(3, 10)
    assert not enumerate_plans(Case.model_validate(load_case("S05").model_dump() | {"remote": ()}))[
        0
    ].complete


def test_reject_corrupt_control() -> None:
    case = load_case("S11")
    for update in (
        {"credits": (("B", "X", 7001), ("B", "Y", 3000))},
        {"support": case.support * 2},
        {"control": (2, 120, 19)},
    ):
        with pytest.raises(ValueError):
            Case.model_validate(case.model_dump() | update)
    original = load_case("S12")
    a, b = original.rows
    with pytest.raises(ValueError):
        Case.model_validate(original.model_dump() | {"rows": (a, (int(b[0]), *b[1:]))})
    best = enumerate_plans(original)[0]
    assert best.rows == (("9007199254740992", "X"), ("9007199254740993", "Y"))
    for wrong in (best.rows[:1], best.rows[:1] * 2, ((a[0], "X"), (b[0], "X"))):
        with pytest.raises(ValueError):
            validate(original, wrong)


@given(st.integers(1, 240), st.integers(1, 240), st.integers(1, 240))
def test_indivisible_capacity(m: int, n: int, supply: int) -> None:
    case = Case(
        k=1,
        supply=(("X", supply),),
        rows=(("A", m, None, ("X",), None), ("B", n, None, ("X",), None)),
        control=(2, m + n, 0),
        groups=(("A", "B"),),
    )
    best = enumerate_plans(case)[0]
    assert best.complete == (m + n <= supply)
    assert best.missing == ("A", "B") and best.deviation is None


def verify_export(case: Case, reported: Audit) -> None:
    """Compare a claimed audit with a full rebuild from raw rows and controls."""
    if validate(case, reported.rows) != reported:
        raise ValueError("unreconciled export")


def test_readback_considers_totals_and_queue() -> None:
    case = load_case("S03")
    best = enumerate_plans(case)[0]
    verify_export(case, best)
    for changed in (replace(best, minutes=()), replace(best, queue=()), replace(best, uncovered=0)):
        with pytest.raises(ValueError):
            verify_export(case, changed)


def test_all_tie_orientations() -> None:
    case = load_case("S12")
    expected = enumerate_plans(case)
    for rows in permutations(case.rows):
        for staff in permutations(case.supply):
            for first, second in product(permutations(("X", "Y")), repeat=2):
                pools = (first, second)
                edited = tuple((k, m, v, pools[i], old) for i, (k, m, v, _, old) in enumerate(rows))
                assert expected == enumerate_plans(
                    Case.model_validate(case.model_dump() | {"rows": edited, "supply": staff})
                )
