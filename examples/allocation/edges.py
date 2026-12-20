"""Eligibility precedes ranking. No commercial score removes a legal edge."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .inputs import Slice
from .rules import ExceptionGrant, Options, Rule, evaluate


@dataclass(frozen=True)
class Market:
    """One dated decision and first rejection reason per disallowed pair."""

    part: Slice
    allowed: Mapping[str, tuple[str, ...]]
    rejected: Mapping[str, Mapping[str, int]]
    options: Mapping[str, Options]
    excluded: tuple[str, ...]
    membership: Mapping[str, str] | None
    policy: tuple[str, ...]


def build_edges(
    part: Slice,
    rules: tuple[Rule, ...] = (),
    grants: tuple[ExceptionGrant, ...] = (),
    *,
    membership: Mapping[str, str] | None = None,
    staff: Mapping[str, tuple[str, ...]] | None = None,
    require: tuple[str, ...] = (),
) -> Market:
    """Omit a proposed layout only to screen capacity before territory construction."""
    if set(require) - {"geography", "language", "product", "channel", "industry", "segment"}:
        raise ValueError("unknown skill or regional criterion")
    opts = evaluate(part, rules, grants)
    sellers = {s.key: s.capacity for s in part.sellers}
    if part.scope.mode == "direct" and (membership is not None or staff is not None):
        raise ValueError("direct assignment cannot change territory")
    if part.scope.mode == "fixed":
        if membership is not None or any(a.prior_territory is None for a in part.accounts):
            raise ValueError("fixed membership")
        membership = {
            a.key: a.prior_territory for a in part.accounts if a.prior_territory is not None
        }
    if membership is None and staff is not None:
        raise ValueError("coverage without membership")
    coverage = staff if staff is not None else {t.key: t.staff for t in part.territories}
    required = {k for k, o in opts.items() if not o.excluded}
    if membership is not None and (
        required - set(membership)
        or set(membership) - opts.keys()
        or set(membership.values()) - coverage.keys()
    ):
        raise ValueError("incomplete layout")
    for team in coverage.values():
        if len(set(team)) != len(team) or set(team) - sellers.keys():
            raise ValueError("unknown or duplicate staff")
    skills: dict[str, set[str]] = defaultdict(set)
    regions: dict[str, set[str]] = defaultdict(set)
    available = set()
    for seller in part.sellers:
        if seller.eligible and seller.capacity:
            available.add(seller.key)
            for skill in seller.skills:
                skills[skill].add(seller.key)
            for region in seller.regions:
                regions[region].add(seller.key)

    allowed = {}
    rejected = {}
    for a in part.accounts:
        option = opts[a.key]
        limits: list[tuple[str, set[str]]] = []
        if option.excluded:
            limits.append(("excluded", set()))
        elif a.status in ("unknown", "pending") or a.minutes is None:
            limits.append(("unresolved", set()))
        elif membership is not None:
            limits.append(("staff", set(coverage[membership[a.key]])))
        limits.extend([("rule", set(option.allowed)), ("unavailable", available)])
        for name in sorted(set(require)):
            value = getattr(a, name)
            index = regions if name == "geography" else skills
            limits.append((name if value else "missing-" + name, index.get(value, set())))
        counts = {}
        pool = set(sellers)
        for reason, choices in limits:
            before = len(pool)
            pool.intersection_update(choices)
            if len(pool) < before:
                counts[reason] = before - len(pool)
        if a.minutes is not None:
            feasible = {k for k in pool if (sellers[k] or 0) >= a.minutes}
            if pool - feasible:
                counts["insufficient-minutes"] = len(pool - feasible)
            pool = feasible
        allowed[a.key] = tuple(sorted(pool))
        rejected[a.key] = MappingProxyType(counts)
    policy = tuple(
        sorted([r.digest() for r in rules] + [g.digest() for g in grants] + list(set(require)))
    )
    return Market(
        part,
        MappingProxyType(allowed),
        MappingProxyType(rejected),
        MappingProxyType(opts),
        tuple(sorted(set(opts) - required)),
        None if membership is None else MappingProxyType(dict(membership)),
        policy,
    )
