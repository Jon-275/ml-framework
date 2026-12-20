"""Compare drawing the map first with jointly changing seats and boundaries."""

from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import product
from typing import Any

from ml_contracts.base import Contract

from .assign import Rows, assign
from .balance import Travel, summarize
from .edges import Market, build_edges
from .inputs import Slice
from .layout import Layout, candidates
from .roles import Coverage, Credits, Role, account_for
from .rules import ExceptionGrant, Rule
from .status import judge
from .units import Graph


@dataclass(frozen=True)
class Scenario:
    """A small fixed-policy trial. All primary seats are distinct within a layout."""

    part: Slice
    graph: Graph
    counts: tuple[int, ...]
    rules: tuple[Rule, ...] = ()
    grants: tuple[ExceptionGrant, ...] = ()
    require: tuple[str, ...] = ()
    roles: tuple[Role, ...] = ()
    credits: Credits = ()
    max_moves: int | None = None
    continuity_first: bool = False
    locked: tuple[tuple[str, str], ...] = ()
    territories: tuple[str, ...] | None = None
    travel: Travel | None = None

    def normalized(self) -> "Scenario":
        """Order independent relations before computing, binding or emitting a trial.

        Preserve multiplicity for validation. Territory labels are intentionally
        ordered since the first K labels determine each candidate's territory set.
        """
        part = Slice.model_validate(self.part)
        if self.graph.inputs != part.digest():
            raise ValueError("stale graph")
        canonical = Slice(
            scope=_ordered(part.scope, "pool", "excluded"),
            control=_ordered(part.control, "accounts", "sellers", "territories"),
            accounts=tuple(_ordered(a, "overlays") for a in part.accounts),
            sellers=tuple(_ordered(x, "skills", "regions") for x in part.sellers),
            territories=tuple(
                _ordered(t, "staff", "predecessors", "neighbors") for t in part.territories
            ),
        )
        adjacent = self.graph.adjacency
        if adjacent:
            edges = tuple(sorted((min(a, b), max(a, b)) for a, b in adjacent.edges))
            adjacent = adjacent.model_copy(update={"edges": edges})
        graph = replace(
            self.graph,
            inputs=canonical.digest(),
            adjacency=adjacent,
            units=tuple(
                sorted(
                    (replace(u, accounts=tuple(sorted(u.accounts))) for u in self.graph.units),
                    key=lambda u: u.key,
                )
            ),
            by=tuple(sorted(self.graph.by)),
            excluded=tuple(sorted(self.graph.excluded)),
            waivers=tuple(sorted(self.graph.waivers, key=lambda w: w.account)),
        )
        return replace(
            self,
            part=canonical,
            graph=graph,
            rules=tuple(
                _ordered(Rule.model_validate(r), "allowed", "accounts")
                for r in sorted(self.rules, key=lambda r: (r.priority, r.key))
            ),
            grants=tuple(sorted(self.grants, key=lambda g: (g.rule, g.account))),
            roles=tuple(sorted(self.roles, key=lambda role: (role.site, role.seller))),
            credits=tuple(sorted(self.credits)),
            require=tuple(sorted(self.require)),
            counts=tuple(sorted(self.counts)),
            locked=tuple(sorted(self.locked)),
            travel=_ordered(self.travel, "entries") if self.travel else None,
        )


def _ordered[T: Contract](row: T, *names: str) -> T:
    """Sort only fields that represent unordered relations, retaining exact keys."""
    return row.model_copy(update={name: tuple(sorted(getattr(row, name))) for name in names})


@dataclass(frozen=True)
class Result:
    """A checked candidate. Missing mandatory work stays in the queue."""

    market: Market
    layout: Layout
    rows: Rows
    coverage: Coverage
    moves: int
    exposed: int
    peak: Fraction | None
    deviation: Fraction | None
    lost: int
    travel: int | None

    @property
    def complete(self) -> bool:
        """Require primary service, including each staffed territory."""
        return not self.coverage.queue and not self.layout.gaps


@dataclass(frozen=True)
class Study:
    """The sequential control and joint alternative from the same set of trials."""

    sequential: Result
    joint: Result
    alternatives: tuple[Result, ...]
    examined: int
    rejected: int
    repair_failed: bool


def _rank(r: Result, continuity: bool) -> tuple[Any, ...]:
    """Keep unknown costs explicit and use complete keys as the final tie-breaker."""
    metrics = ((r.peak is None, r.peak), (r.deviation is None, r.deviation))
    disruption = (r.exposed, r.moves)
    owners = dict(r.rows)
    penalties: Counter[int] = Counter()
    for priority, k, pool in r.market.preferences:
        penalties[priority] += owners[k] not in pool
    unknown_queue = sum(
        a.potential is None and a.key in r.coverage.queue for a in r.market.part.accounts
    )
    locked_gaps = sum(a.protected and a.key in r.coverage.queue for a in r.market.part.accounts)
    return (
        not r.complete,
        len(r.coverage.queue),
        locked_gaps,
        unknown_queue,
        r.lost,
        len(r.layout.gaps),
        *(disruption + metrics if continuity else metrics + disruption),
        (r.travel is None, r.travel),
        tuple(penalties[p] for p in sorted(penalties)),
        tuple((k, x or "") for k, x in r.rows),
        r.layout.membership,
        r.layout.staff,
    )


def _score(s: Scenario, layout: Layout, market: Market, rows: Rows) -> Result | None:
    """Recheck whole units, covered components, combined service and moves."""
    owners = dict(rows)
    if any(len({owners[k] for k in u.accounts}) > 1 for u in s.graph.units):
        return None
    if s.graph.adjacency:
        for _, seller in layout.staff:
            if len(s.graph.components(k for k, x in rows if x == seller)) > 1:
                return None
    moved = [
        a for a in s.part.accounts if owners[a.key] and a.prior_owner not in (None, owners[a.key])
    ]
    if s.max_moves is not None and len(moved) > s.max_moves:
        return None
    try:
        coverage = account_for(market, rows, s.roles, s.credits)
    except ValueError:
        return None
    available = {x.key: x.capacity for x in s.part.sellers if x.eligible and x.capacity is not None}
    primary = {x for _, x in rows if x is not None}
    serving = primary | {role.seller for role in s.roles}
    peak = max(
        (Fraction(m, available[x]) for x, m in coverage.loads if x in serving and available.get(x)),
        default=None,
    )
    values = dict.fromkeys(primary, 0)
    lost = 0
    missing = False
    for a in s.part.accounts:
        if a.key in coverage.excluded:
            continue
        owner = owners[a.key]
        if a.potential is None:
            missing = True
        elif owner is None:
            lost += a.potential
        else:
            values[owner] += a.potential
    deviation = None
    capacity = sum(available[x] for x in primary)
    if capacity and not missing and (total := sum(values.values())):
        deviation = max(
            abs(Fraction(v, total) - Fraction(available[x], capacity)) for x, v in values.items()
        )
    travel = None
    if s.travel:
        report = summarize(
            s.part,
            tuple((k, layout.accounts.get(k), x) for k, x in rows),
            tuple((t, x, available[x]) for t, x in layout.staff),
            travel=s.travel,
        )
        legs = [r.travel for r in report.sellers.rows]
        if None not in legs:
            travel = sum(m for m in legs if m is not None)
    return Result(
        market,
        layout,
        rows,
        coverage,
        len(moved),
        sum(a.opened is not None for a in moved),
        peak,
        deviation,
        lost,
        travel,
    )


def search(s: Scenario) -> Study:
    """Compare all legal tiny options or refuse oversized trials without a verdict."""
    s = s.normalized()
    if len(dict(s.locked)) != len(s.locked):
        raise ValueError("duplicate boundary lock")
    raw = build_edges(s.part, s.rules, s.grants, require=s.require)
    layouts = candidates(
        s.part,
        s.graph,
        raw.allowed,
        counts=s.counts,
        locked=dict(s.locked),
        territories=s.territories,
        allow_partial=True,
    )
    if len(layouts) > 5000 or len(layouts) * 2 ** len(s.graph.units) > 200000:
        raise ValueError("joint reference budget exceeded")
    examined = rejected = 0
    trials = []
    repairs = []
    for layout in layouts:
        market = build_edges(
            s.part,
            s.rules,
            s.grants,
            membership=layout.accounts,
            staff=layout.coverage,
            require=s.require,
        )
        trial = assign(
            market, max_moves=s.max_moves, continuity_first=s.continuity_first, method="repair"
        )
        status = judge(market, trial)
        if status.coverage is not None and trial.rows is not None:
            repair = _score(s, layout, market, trial.rows)
            if repair is not None:
                repairs.append(repair)
        # A fixed-graph repair can miss a valid subset after service and credit checks.
        # Each staffed book has one seat, so every whole unit has at most two options.
        pools = [
            set.intersection(*(set(market.allowed[k]) for k in u.accounts)) for u in s.graph.units
        ]
        for picks in product(*[(*sorted(pool), None) for pool in pools]):
            examined += 1
            selected = {k: x for u, x in zip(s.graph.units, picks, strict=True) for k in u.accounts}
            rows = tuple((a.key, selected.get(a.key)) for a in s.part.accounts)
            result = _score(s, layout, market, rows)
            if result is None:
                rejected += 1
            else:
                trials.append(result)
    if not trials:
        raise ValueError("no checked layout under current constraints")
    trials.sort(key=lambda r: _rank(r, s.continuity_first))

    def balance_first(r: Result) -> tuple[int, int]:
        """Choose minimum peak account count and least boundary disruption before staffing."""
        counts = dict.fromkeys(r.layout.coverage, 0)
        for t in r.layout.accounts.values():
            counts[t] += 1
        return max(counts.values()), len(r.layout.changes)

    sequential = min(
        repairs or trials, key=lambda r: (balance_first(r), _rank(r, s.continuity_first))
    )
    return Study(sequential, trials[0], tuple(trials), examined, rejected, not repairs)
