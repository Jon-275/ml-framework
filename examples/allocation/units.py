"""Form whole groups before drawing boundaries. Keep connectivity at site grain."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from ml_contracts.base import NonEmpty, distinct

from .inputs import Account, Slice
from .scope import Interval, Key, Time


class Adjacency(Interval):
    """One approved undirected site graph. No coordinate-based inference."""

    source: Key
    revision: Key
    available: Time
    edges: tuple[tuple[Key, Key], ...]


class Remote(Interval):
    """In this fixture only the named planner can waive geography."""

    account: Key
    decision: Key
    rule: Key
    revision: Key
    available: Time
    approved_by: Key
    reason: NonEmpty


@dataclass(frozen=True)
class Unit:
    """A component's stable representative is its smallest in-scope account ID."""

    key: str
    accounts: tuple[str, ...]
    minutes: int | None
    potential: int
    missing: int


type Dimension = Literal["site", "prior_territory", "geography", "industry", "segment"]


@dataclass(frozen=True)
class Graph:
    """One frozen slice. Remote sites never connect geographic components."""

    inputs: str
    units: tuple[Unit, ...]
    excluded: tuple[str, ...]
    adjacency: Adjacency | None
    waivers: tuple[Remote, ...]
    by: tuple[Dimension, ...]

    @property
    def remote(self) -> tuple[str, ...]:
        """Return a stable list for the exceptions report."""
        return tuple(w.account for w in self.waivers)

    @property
    def edges(self) -> tuple[tuple[str, str], ...]:
        """Return undirected account-level edges."""
        return self.adjacency.edges if self.adjacency else ()

    def components(self, accounts: Iterable[str]) -> tuple[tuple[str, ...], ...]:
        """Compute connected components induced only by these non-exempt sites."""
        remaining = set(accounts) - set(self.remote)
        if self.adjacency is None:
            raise ValueError("no adjacency source")
        neighbors: dict[str, set[str]] = defaultdict(set)
        for left, right in self.edges:
            neighbors[left].add(right)
            neighbors[right].add(left)
        result = []
        while remaining:
            pending = {min(remaining)}
            reached = set()
            while pending:
                key = pending.pop()
                reached.add(key)
                remaining.remove(key)
                pending.update(neighbors[key] & remaining)
            result.append(tuple(sorted(reached)))
        return tuple(result)


def build_units(
    part: Slice,
    *,
    by: tuple[Dimension, ...] = (),
    adjacency: Adjacency | None = None,
    waivers: tuple[Remote, ...] = (),
) -> Graph:
    """Union parents and group locks, optionally coarsening by a full dimension tuple."""
    ids = {a.key for a in part.accounts}
    excluded = {a.key for a in part.accounts if a.key in part.scope.excluded or a.status == "house"}
    active = ids - excluded
    if adjacency is not None:
        adjacency = Adjacency.model_validate(adjacency)
        seen = set()
        for left, right in adjacency.edges:
            edge = frozenset((left, right))
            if len(edge) != 2 or edge - ids or edge in seen:
                raise ValueError("ambiguous edge")
            seen.add(edge)
    waivers = tuple(sorted(map(Remote.model_validate, waivers), key=lambda w: w.account))
    distinct(tuple(w.account for w in waivers), "remote exception")
    for w in waivers:
        if (
            not adjacency
            or w.account not in active
            or w.decision != part.scope.decision
            or w.approved_by != part.scope.planner
            or not w.reason.strip()
        ):
            raise ValueError("unauthorized geography exception")
    dated: tuple[Remote | Adjacency, ...] = waivers if not adjacency else (*waivers, adjacency)
    for row in dated:
        if (
            row.start > part.control.start
            or row.end < part.control.end
            or row.available > part.scope.cutoff
        ):
            raise ValueError("geography evidence outside slice")
    links = {key: key for key in ids}

    def root(key: str) -> str:
        """Compress paths so a large parent stays a single group."""
        while key != links[key]:
            links[key] = links[links[key]]
            key = links[key]
        return key

    groups: dict[str, str] = {}
    buckets: dict[tuple[str, ...], str] = {}
    for a in part.accounts:
        peers = []
        if a.parent:
            peers.append(a.parent)
        if a.group:
            peers.append(groups.setdefault(a.group, a.key))
        if by and a.key in active:
            values = tuple(getattr(a, name) for name in by)
            if None in values:
                raise ValueError("missing grouping dimension")
            peers.append(buckets.setdefault(values, a.key))
        for peer in peers:
            links[root(a.key)] = root(peer)
    members: dict[str, list[Account]] = defaultdict(list)
    for a in part.accounts:
        if a.key in active:
            members[root(a.key)].append(a)
    units = []
    for group in members.values():
        minutes = [a.minutes for a in group if a.minutes is not None]
        units.append(
            Unit(
                group[0].key,
                tuple(a.key for a in group),
                sum(minutes) if len(minutes) == len(group) else None,
                sum(a.potential for a in group if a.potential is not None),
                sum(a.potential is None for a in group),
            )
        )
    return Graph(part.digest(), tuple(units), tuple(sorted(excluded)), adjacency, waivers, by)
