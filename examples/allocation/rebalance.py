"""Compare retention, minimum repair and unconstrained boundary search under one policy."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from fractions import Fraction

from .disruption import Book, Disruption, compare, incumbent, proposed
from .inputs import Control, Slice
from .joint import Result, Scenario, search
from .units import build_units


@dataclass(frozen=True)
class Alternative:
    """A possible draft plus the most affected seller on each known measure."""

    result: Result
    diff: Disruption
    worst_loss: tuple[str, int] | None
    worst_load: tuple[str, Fraction] | None


@dataclass(frozen=True)
class Review:
    """Keep the current ledger even when hard rules make it unavailable."""

    current: Book
    keep: Alternative | None
    repair: Alternative
    rebuild: Alternative
    frontier: tuple[Alternative, ...]


@dataclass(frozen=True)
class Sensitivity:
    """Owner differences from the central rebuild, including newly queued work."""

    scenario: str
    changed: tuple[str, ...]
    review: Review


def _price(before: Book, r: Result) -> Alternative:
    """Compute matched known opportunity losses and all-role utilization."""
    part = r.market.part
    owners = dict(r.rows)
    losses: Counter[str] = Counter()
    for a in part.accounts:
        if a.key not in r.coverage.excluded and a.potential is not None:
            old, new = a.prior_owner, owners[a.key]
            if old:
                losses[old] += a.potential
            if new:
                losses[new] -= a.potential
    loads = dict(r.coverage.loads)
    usage = {s.key: Fraction(loads[s.key], s.capacity) for s in part.sellers if s.capacity}
    loss = min(((-v, x) for x, v in losses.items() if v > 0), default=None)
    peak = min(((-v, x) for x, v in usage.items()), default=None)
    return Alternative(
        r,
        compare(before, proposed(r)),
        (loss[1], -loss[0]) if loss else None,
        (peak[1], -peak[0]) if peak else None,
    )


type Cost = tuple[Fraction | int | None, ...]


def _cost(a: Alternative) -> Cost:
    """Keep unknowns incomparable to measured values, never numeric zero."""
    r, d = a.result, a.diff
    return (r.peak, r.deviation, r.exposed, r.moves, len(d.boundary_changes), d.cost, r.travel)


def _dominates(left: Cost, right: Cost) -> bool:
    """A strict improvement needs comparable measures and no regressions."""
    return left != right and all(
        x == y or (x is not None and y is not None and x < y)
        for x, y in zip(left, right, strict=True)
    )


def rebalance(s: Scenario) -> Review:
    """Keep the exact incumbent when legal, repair continuity first and compare the rebuild.

    Report one canonical complete witness per nondominated objective vector.
    Return partials for diagnosis only when no feasible alternative exists.
    """
    study = search(s)
    current = incumbent(s.part)
    old = current.index()
    keep = None
    frontier: dict[Cost, Alternative] = {}
    eligible = [r for r in study.alternatives if r.complete]
    if len(eligible) > 5000:
        raise ValueError("frontier exceeds tiny review budget")
    for r in eligible:
        candidate = _price(current, r)
        if keep is None and proposed(r).index() == old:
            keep = candidate
        cost = _cost(candidate)
        if cost in frontier or any(_dominates(other, cost) for other in frontier):
            continue
        frontier = {other: item for other, item in frontier.items() if not _dominates(cost, other)}
        frontier[cost] = candidate
    repair = min(
        eligible or study.alternatives,
        key=lambda r: (len(r.coverage.queue), r.lost, r.exposed, r.moves, len(r.layout.changes)),
    )
    return Review(
        current,
        keep,
        _price(current, repair),
        _price(current, study.joint),
        tuple(frontier.values()),
    )


def perturb(
    s: Scenario,
    label: str,
    *,
    control: Control,
    potential: Mapping[str, int | None] | None = None,
    minutes: Mapping[str, int | None] | None = None,
    absence: Mapping[str, int] | None = None,
    eligible: Mapping[str, bool | None] | None = None,
) -> Scenario:
    """Build an explicit sensitivity using independently declared replacement totals."""
    c = s.part.control
    if label == c.scenario or label != control.scenario:
        raise ValueError("require a separate scenario revision")
    potential = potential or {}
    minutes = minutes or {}
    absence = absence or {}
    eligible = eligible or {}
    if (set(potential) | set(minutes)) - set(c.accounts) or (set(absence) | set(eligible)) - set(
        c.sellers
    ):
        raise ValueError("unknown shock key")
    accounts = tuple(
        a.model_copy(
            update={
                "minutes": minutes.get(a.key, a.minutes),
                "potential": potential.get(a.key, a.potential),
            }
        )
        for a in s.part.accounts
    )
    sellers = tuple(
        x.model_copy(
            update={
                "absence": absence.get(x.key, x.absence),
                "eligible": eligible.get(x.key, x.eligible),
            }
        )
        for x in s.part.sellers
    )
    part = Slice(
        scope=s.part.scope,
        control=control,
        accounts=accounts,
        sellers=sellers,
        territories=s.part.territories,
    )
    graph = build_units(part, by=s.graph.by, adjacency=s.graph.adjacency, waivers=s.graph.waivers)
    return replace(s, part=part, graph=graph)


def stress(s: Scenario, variants: tuple[Scenario, ...]) -> tuple[Sensitivity, ...]:
    """Refuse unmatched policy, roster, baseline or service windows."""
    central = rebalance(s).rebuild.result
    labels = {s.part.control.scenario}
    rows = []
    for trial in variants:
        c = trial.part.control
        label = c.scenario
        expected = perturb(
            s,
            label,
            control=c,
            minutes={a.key: a.minutes for a in trial.part.accounts},
            potential={a.key: a.potential for a in trial.part.accounts},
            absence={x.key: x.absence for x in trial.part.sellers},
            eligible={x.key: x.eligible for x in trial.part.sellers},
        )
        if (
            expected != trial
            or label in labels
            or (c.start, c.end, c.currency, c.scale)
            != (
                s.part.control.start,
                s.part.control.end,
                s.part.control.currency,
                s.part.control.scale,
            )
        ):
            raise ValueError("unmatched sensitivity")
        labels.add(label)
        review = rebalance(trial)
        revised = dict(review.rebuild.result.rows)
        rows.append(
            Sensitivity(label, tuple(k for k, x in central.rows if revised[k] != x), review)
        )
    return tuple(rows)
