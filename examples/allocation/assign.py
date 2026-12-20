"""Bounded integer search for one interval. A queue is a diagnostic, never coverage."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import islice, product
from math import prod

from .edges import Market
from .inputs import Account

type Rows = tuple[tuple[str, str | None], ...]


@dataclass(frozen=True)
class Trial:
    """Termination and feasibility are judged separately in status."""

    rows: Rows | None
    examined: int
    space: int
    method: str
    max_moves: int | None
    continuity_first: bool


def _groups(graph: Market) -> list[tuple[Account, ...]]:
    """Choose one primary per connected family."""
    lookup = {a.key: a for a in graph.part.accounts}
    return [tuple(lookup[k] for k in sites) for sites in graph.families()]


def _options(graph: Market, group: tuple[Account, ...]) -> list[str]:
    """Share an eligible primary across the whole unit or leave it unresolved."""
    return sorted(set.intersection(*(set(graph.allowed[a.key]) for a in group)))


def _changed(a: Account, x: str) -> bool:
    """Initial ownership is not a transfer."""
    return a.prior_owner is not None and a.prior_owner != x


def _rank(
    graph: Market, rows: Rows, limit: int | None, continuity: bool
) -> tuple[object, ...] | None:
    """Reject overloads and minimize coverage gaps before exact rational imbalance."""
    accounts = {a.key: a for a in graph.part.accounts}
    capacity = {
        s.key: s.capacity for s in graph.part.sellers if s.eligible and s.capacity is not None
    }
    load = dict.fromkeys(capacity, 0)
    value = load.copy()
    unknown = any(a.potential is None for k, a in accounts.items() if k not in graph.excluded)
    moves = exposed = queued = lost = locked_gaps = 0
    unknown_queue = 0
    for k, x in rows:
        a = accounts[k]
        if k in graph.excluded:
            continue
        if x is None:
            queued += 1
            locked_gaps += a.protected or (limit == 0 and a.prior_owner is not None)
            if a.potential is not None:
                lost += a.potential
            else:
                unknown_queue += 1
            continue
        moves += _changed(a, x)
        exposed += _changed(a, x) and a.opened is not None
        load[x] += a.minutes or 0
        if load[x] > capacity[x] or limit is not None and moves > limit:
            return None
        if a.potential is not None:
            value[x] += a.potential
    owners = dict(rows)
    penalties: Counter[int] = Counter()
    for priority, site, pool in graph.preferences:
        penalties[priority] += owners[site] not in pool
    peak = max((Fraction(load[s], n) for s, n in capacity.items() if n), default=Fraction())
    gap = Fraction()
    if not unknown and (total := sum(value.values())) and sum(capacity.values()):
        supply = sum(capacity.values())
        gap = max(abs(Fraction(value[s], total) - Fraction(n, supply)) for s, n in capacity.items())
    metrics = (exposed, moves, peak, gap) if continuity else (peak, gap, exposed, moves)
    return (
        queued,
        locked_gaps,
        unknown_queue,
        lost,
        *metrics,
        tuple(penalties[p] for p in sorted(penalties)),
        tuple((k, x or "") for k, x in rows),
    )


def assign(
    graph: Market,
    *,
    method: str = "exact",
    budget: int = 100000,
    max_moves: int | None = None,
    continuity_first: bool = False,
) -> Trial:
    """Compare retention, scarce-first repair and bounded complete enumeration."""
    if graph.membership is None and graph.part.scope.mode != "direct":
        raise ValueError("assignment requires a layout or direct pool")
    if (
        method not in ("exact", "repair", "retain")
        or type(budget) is not int
        or not 0 <= budget <= 100000
    ):
        raise ValueError("invalid search")
    if max_moves is not None and (type(max_moves) is not int or max_moves < 0):
        raise ValueError("invalid movement budget")
    groups = _groups(graph)
    domains = [_options(graph, g) for g in groups]
    space = prod(len(d) + 1 for d in domains)
    keys = [a.key for a in graph.part.accounts]
    if not budget:
        return Trial(None, 0, space, method, max_moves, continuity_first)
    if method == "exact":
        best: tuple[object, ...] | None = None
        winner = None
        examined = 0
        for picks in islice(product(*[(*d, None) for d in domains]), budget):
            examined += 1
            taken = {a.key: x for g, x in zip(groups, picks, strict=True) for a in g}
            rows = tuple((k, taken.get(k)) for k in keys)
            rank = _rank(graph, rows, max_moves, continuity_first)
            if rank is not None and (best is None or rank < best):
                best, winner = rank, rows
        return Trial(winner, examined, space, method, max_moves, continuity_first)

    remaining = {s.key: s.capacity or 0 for s in graph.part.sellers}
    chosen: dict[str, str] = {}
    moves = 0

    def order(i: int) -> tuple[int, ...]:
        """Retain old accounts first, or repair by resolving locks and scarce groups first."""
        group = groups[i]
        if method == "retain":
            return (not any(a.prior_owner for a in group), i)
        return (
            not any(a.protected or (max_moves == 0 and a.prior_owner) for a in group),
            len(domains[i]),
            -sum(a.minutes or 0 for a in group),
            i,
        )

    for i in sorted(range(len(groups)), key=order):
        group = groups[i]
        needed = sum(a.minutes or 0 for a in group)
        choices = []
        for x in domains[i]:
            delta = sum(_changed(a, x) for a in group)
            if remaining[x] >= needed and (max_moves is None or moves + delta <= max_moves):
                choices.append((delta, -remaining[x], x))
        if choices:
            delta, _, x = min(choices)
            remaining[x] -= needed
            moves += delta
            chosen.update({a.key: x for a in group})
    return Trial(
        tuple((k, chosen.get(k)) for k in keys), 1, space, method, max_moves, continuity_first
    )
