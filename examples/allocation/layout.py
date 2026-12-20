"""Bounded reference construction. Candidates still need independent validation."""

from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass
from itertools import product

from ml_contracts.base import distinct

from .inputs import Slice
from .units import Graph, Unit, build_units


@dataclass(frozen=True)
class Layout:
    """One provisional partition and a distinct primary per staffed territory."""

    graph: Graph
    membership: tuple[tuple[str, str], ...]
    staff: tuple[tuple[str, str], ...]
    gaps: tuple[str, ...]
    changes: tuple[str, ...]
    unplaceable: tuple[str, ...] = ()

    @property
    def provisional(self) -> bool:
        """Local staffing checks never confer global certification."""
        return True

    @property
    def accounts(self) -> dict[str, str]:
        """Expand unit membership at the input account grain."""
        books = dict(self.membership)
        return {k: books[u.key] for u in self.graph.units for k in u.accounts}

    @property
    def coverage(self) -> dict[str, tuple[str, ...]]:
        """Include unstaffed books explicitly."""
        return {t: (x,) for t, x in self.staff} | {t: () for t in self.gaps}


def _grow(
    graph: Graph, books: tuple[str, ...], pools: dict[str, set[str]], locks: Mapping[str, str]
) -> Iterator[dict[str, str]]:
    """Seed locked units and try adjacent labels first, retaining every cut and swap."""
    unit_for = {k: u.key for u in graph.units for k in u.accounts}
    neighbors: dict[str, set[str]] = {u.key: set() for u in graph.units}
    for a, b in graph.edges:
        if a in unit_for and b in unit_for and not {a, b}.intersection(graph.remote):
            neighbors[unit_for[a]].add(unit_for[b])
            neighbors[unit_for[b]].add(unit_for[a])
    picked: dict[str, str] = {}

    def priority(u: Unit) -> tuple[bool, bool, int, str]:
        """Break ties between frontier units by scarcity then stable ID."""
        return (u.key not in locks, neighbors[u.key].isdisjoint(picked), len(pools[u.key]), u.key)

    def grow() -> Iterator[dict[str, str]]:
        """Stop when remaining units cannot populate every empty book."""
        empty = set(books) - set(picked.values())
        if len(empty) > len(graph.units) - len(picked):
            return
        if len(picked) == len(graph.units):
            yield picked.copy()
            return
        unit = min((u for u in graph.units if u.key not in picked), key=priority)
        adjacent = {picked[k] for k in neighbors[unit.key] if k in picked}
        for t in sorted(books, key=lambda b: (b not in adjacent, b)):
            if locks.get(unit.key, t) == t:
                picked[unit.key] = t
                yield from grow()
                del picked[unit.key]

    yield from grow()


def candidates(
    part: Slice,
    graph: Graph,
    allowed: Mapping[str, Collection[str]],
    *,
    counts: tuple[int, ...],
    allow_partial: bool = False,
    locked: Mapping[str, str] | None = None,
    territories: tuple[str, ...] | None = None,
) -> tuple[Layout, ...]:
    """Try K prefixes of the declared book order. Locks bind unit IDs to labels.

    Use pre-territory account pools. Every legal staffing for a valid cut is
    retained. On a failed cut report the best simultaneous partial staffings.
    With allow_partial, also retain sellers for subsets and vacancies.
    Require account-level assignment validation before comparing those trials.
    The tiny reference refuses oversized products instead of truncating silently.
    """
    part.scope.authorize("layout")
    if build_units(part, by=graph.by, adjacency=graph.adjacency, waivers=graph.waivers) != graph:
        raise ValueError("stale graph")
    labels = tuple(t.key for t in part.territories) if territories is None else territories
    distinct(labels, "territories")
    if (
        not counts
        or any(type(k) is not int or not 1 <= k <= len(labels) for k in counts)
        or len(set(counts)) != len(counts)
        or any(not isinstance(t, str) or not t.strip() for t in labels)
    ):
        raise ValueError("invalid K or territory labels")
    locks = locked or {}
    if set(locks) - {u.key for u in graph.units} or set(locks.values()) - set(labels):
        raise ValueError("unknown unit or boundary")
    accounts = {a.key: a for a in part.accounts}
    sellers = {s.key: s for s in part.sellers}
    if (
        accounts.keys() - set(graph.excluded) - allowed.keys()
        or allowed.keys() - accounts.keys()
        or any(isinstance(xs, str) or set(xs) - sellers.keys() for xs in allowed.values())
    ):
        raise ValueError("inconsistent eligibility")
    available = {s.key: s.capacity for s in part.sellers if s.eligible and s.capacity is not None}
    n = len(graph.units)
    if n > 100 or sum(k**n * (len(available) + 1) ** k for k in counts if k <= n) > 200000:
        raise ValueError("tiny layouts only")
    pools = {}
    for u in graph.units:
        pool = set(available)
        for key in u.accounts:
            a = accounts[key]
            pool.intersection_update(allowed[key])
            if a.protected:
                pool.intersection_update((a.prior_owner,))
            if a.status in ("pending", "unknown"):
                pool.clear()
        pools[u.key] = pool
    # Units without any common seller are queued, never geographic bridges.
    # Keep provisional membership for roster accounting only.
    unplaceable = (
        tuple(sorted(k for u in graph.units if not pools[u.key] for k in u.accounts))
        if allow_partial
        else ()
    )
    results: list[Layout] = []
    for count in sorted(counts):
        books = labels[:count]
        for membership in _grow(graph, books, pools, locks):
            choices: list[tuple[str | None, ...]] = []
            for book in books:
                units = [u for u in graph.units if membership[u.key] == book]
                sites = [k for u in units for k in u.accounts if k not in unplaceable]
                if graph.adjacency and len(graph.components(sites)) > 1:
                    break
                effort = [u.minutes for u in units if u.minutes is not None]
                if allow_partial:
                    partial = set.union(*(pools[u.key] for u in units))
                    choices.append((*sorted(partial), None))
                    continue
                eligible = set.intersection(*(pools[u.key] for u in units))
                choices.append(
                    (
                        *sorted(
                            x
                            for x in eligible
                            if len(effort) == len(units) and available[x] >= sum(effort)
                        ),
                        None,
                    )
                )
            if len(choices) != count:
                continue
            changed = tuple(
                sorted(
                    k
                    for u in graph.units
                    for k in u.accounts
                    if accounts[k].prior_territory
                    and accounts[k].prior_territory != membership[u.key]
                )
            )
            staffings = []
            for sellers_for_books in product(*choices):
                pairs = tuple(zip(books, sellers_for_books, strict=True))
                staff = tuple((t, x) for t, x in pairs if x is not None)
                if len({x for _, x in staff}) != len(staff):
                    continue
                gaps = tuple(t for t, x in pairs if x is None)
                staffings.append(
                    Layout(
                        graph, tuple(sorted(membership.items())), staff, gaps, changed, unplaceable
                    )
                )
            fewest = min(len(x.gaps) for x in staffings)
            results.extend(x for x in staffings if allow_partial or len(x.gaps) == fewest)
    return tuple(
        sorted(results, key=lambda x: (len(x.gaps), len(x.changes), x.membership, x.staff))
    )
