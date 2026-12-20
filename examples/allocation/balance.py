"""Reconcile per-period views of an incumbent or draft. No eligibility verdict."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction

from pydantic import NonNegativeInt

from .baseline import Row
from .inputs import Slice, Variant
from .scope import Interval, Key, Time


class Travel(Interval):
    """Approved one-way minutes between account and seller for the slice."""

    source: Key
    revision: Key
    available: Time
    entries: tuple[tuple[Key, Key, NonNegativeInt], ...]


@dataclass(frozen=True)
class Metrics:
    """Counts and shares for one book or seller, with unknown denominators withheld."""

    key: str
    count: int
    installed: int
    potential: int
    missing: int
    unassigned: int
    minutes: int | None
    capacity: int | None
    gap: int | None
    utilization: Fraction | None
    demand_share: Fraction | None
    potential_share: Fraction | None
    capacity_share: Fraction | None
    deviation: Fraction | None
    largest_share: Fraction | None
    concentration: Fraction | None
    travel: int | None


@dataclass(frozen=True)
class View:
    """Worst known utilization and imbalance, and an indivisibility bound."""

    rows: tuple[Metrics, ...]
    worst_utilization: Fraction | None
    worst_deviation: Fraction | None
    lower_bound: Fraction | None


@dataclass(frozen=True)
class Balance:
    """Matched totals count each in-scope account once, including queued sites."""

    sellers: View
    territories: View
    excluded: tuple[str, ...]
    unresolved: tuple[str, ...]
    missing: int
    unassigned: int
    unassigned_minutes: int | None
    unallocated_capacity: tuple[tuple[str, int | None], ...]


def _sum(values: list[int | None]) -> int | None:
    """Keep partial effort and travel unknown."""
    return None if None in values else sum(v for v in values if v is not None)


def _ratio(n: int | None, d: int | None) -> Fraction | None:
    """A zero denominator has no share."""
    return Fraction(n, d) if d and n is not None else None


def summarize(
    part: Slice,
    rows: tuple[Row, ...],
    allocations: tuple[tuple[str, str, int], ...],
    *,
    variant: Variant = "central",
    travel: Travel | None = None,
) -> Balance:
    """Declare split minutes per territory and seller. Report idle headroom separately.

    Ownerless sites remain in their known book. Known potential shares use
    all in-scope known amounts. A vacancy or missing amount suppresses the
    parity bound. Diagnostics retain incumbent overloads as negative gaps.
    """
    accounts = {a.key: a for a in part.accounts}
    supply = {s.key: s.capacity for s in part.sellers}
    excluded = {k for k, a in accounts.items() if k in part.scope.excluded or a.status == "house"}
    if len(rows) != len(accounts) or {k for k, _, _ in rows} != accounts.keys():
        raise ValueError("wrong account roster")
    minutes: dict[tuple[str, str], int] = {}
    allocated: Counter[str] = Counter()
    books: dict[str, int | None] = {t.key: 0 for t in part.territories}
    for t, x, m in allocations:
        limit = supply.get(x)
        if (
            not isinstance(t, str)
            or not t.strip()
            or type(m) is not int
            or m < 0
            or (t, x) in minutes
            or limit is None
            or allocated[x] + m > limit
        ):
            raise ValueError("invalid shared capacity")
        minutes[t, x] = m
        allocated[x] += m
        books[t] = (books.get(t) or 0) + m
    distances: dict[tuple[str, str], int] = {}
    if travel:
        travel = Travel.model_validate(travel)
        if (
            travel.available > part.scope.cutoff
            or travel.start > part.control.start
            or travel.end < part.control.end
        ):
            raise ValueError("travel outside decision window")
        for k, x, m in travel.entries:
            if k not in accounts or x not in supply or (k, x) in distances:
                raise ValueError("invalid travel key")
            distances[k, x] = m
    per_owner: dict[str, list[str]] = defaultdict(list)
    per_book: dict[str, list[str]] = defaultdict(list)
    trips: dict[str, int | None] = {}
    queue: set[str] = set()
    for k, book, seller in rows:
        if k in excluded:
            if seller is not None:
                raise ValueError("excluded site has an owner")
            continue
        if book is not None:
            if not isinstance(book, str) or not book.strip():
                raise ValueError("invalid book")
            per_book[book].append(k)
            books.setdefault(book, 0)
        if seller is None:
            queue.add(k)
            continue
        if seller not in supply or (book is not None and (book, seller) not in minutes):
            raise ValueError("undeclared seller allocation")
        per_owner[seller].append(k)
        trips[k] = distances.get((k, seller))
    active = accounts.keys() - excluded
    values = {k: accounts[k].estimate(variant) for k in active}
    known = {k: v for k, v in values.items() if v is not None}
    total = sum(known.values())
    demand = _sum([accounts[k].minutes for k in active])
    missing = len(active) - len(known)

    def view(roster: dict[str, list[str]], limits: dict[str, int | None]) -> View:
        """Rebuild shares separately at each grain, including empty rows."""
        capacity = _sum(list(limits.values()))
        metrics = []
        for key, limit in sorted(limits.items()):
            ids = roster[key]
            effort = _sum([accounts[k].minutes for k in ids])
            shares = [known[k] for k in ids if k in known]
            potential = sum(shares)
            amount = _ratio(potential, total)
            weight = _ratio(limit, capacity)
            metrics.append(
                Metrics(
                    key,
                    len(ids),
                    sum(accounts[k].installed for k in ids),
                    potential,
                    len(ids) - len(shares),
                    sum(known[k] for k in ids if k in queue and k in known),
                    effort,
                    limit,
                    limit - effort if limit is not None and effort is not None else None,
                    _ratio(effort, limit),
                    _ratio(effort, demand),
                    amount,
                    weight,
                    amount - weight if amount is not None and weight is not None else None,
                    _ratio(max(shares, default=0), potential),
                    _ratio(sum(v * v for v in shares), potential**2),
                    _sum([trips.get(k) for k in ids]) if travel else None,
                )
            )
        bound = None
        if (
            total
            and capacity
            and not queue
            and not missing
            and sum(r.count for r in metrics) == len(active)
        ):
            # Even the largest capacity share cannot split the largest account.
            bound = max(
                Fraction(),
                Fraction(max(known.values()), total)
                - Fraction(max(v for v in limits.values() if v is not None), capacity),
            )
        return View(
            tuple(metrics),
            max((r.utilization for r in metrics if r.utilization is not None), default=None),
            max((abs(r.deviation) for r in metrics if r.deviation is not None), default=None),
            bound,
        )

    return Balance(
        view(per_owner, supply),
        view(per_book, books),
        tuple(sorted(excluded)),
        tuple(sorted(queue)),
        missing,
        sum(known[k] for k in queue if k in known),
        _sum([accounts[k].minutes for k in queue]),
        tuple(sorted((x, m - allocated[x] if m is not None else None) for x, m in supply.items())),
    )
