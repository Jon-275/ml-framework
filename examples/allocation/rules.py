"""Explicit per-account owner restrictions for the reference policy."""

from dataclasses import dataclass
from typing import Annotated, Literal

from ml_contracts.base import distinct
from pydantic import Field, NonNegativeInt

from .inputs import Slice
from .scope import Interval, Key, Time


class Rule(Interval):
    """An approved list for one or more sites, including whole protected groups."""

    key: Key
    revision: Key
    available: Time
    owner: Key
    layer: Literal["primary"]
    priority: NonNegativeInt
    hard: bool
    accounts: tuple[Key, ...]
    allowed: tuple[Key, ...]
    authority: Key | None = None


class ExceptionGrant(Interval):
    """An explicit waiver for a single site and rule revision."""

    available: Time
    decision: Key
    rule: Key
    revision: Key
    account: Key
    approved_by: Key
    rationale: Annotated[str, Field(pattern=r"\S", max_length=512)]


@dataclass(frozen=True)
class Options:
    """Hard intersection, preferred sets in priority order and binding evidence."""

    allowed: tuple[str, ...]
    preferences: tuple[tuple[str, ...], ...]
    conflict: tuple[tuple[str, str], ...]
    excluded: bool

    def penalties(self, seller: str) -> tuple[bool, ...]:
        """Prefer earlier satisfied rules before comparing remaining minutes."""
        return tuple(seller not in pool for pool in self.preferences)


def evaluate(
    part: Slice, rules: tuple[Rule, ...] = (), grants: tuple[ExceptionGrant, ...] = ()
) -> dict[str, Options]:
    """Validate active rules for the entire slice. Preserve conflicts even on excluded sites."""
    part = Slice.model_validate(part)
    accounts = set(part.control.accounts)
    sellers = set(part.control.sellers)
    active: dict[str, Rule] = {}
    waived: set[tuple[str, str]] = set()
    entries: tuple[Rule | ExceptionGrant, ...] = (*rules, *grants)
    for entry in entries:
        if (
            entry.available > part.scope.cutoff
            or entry.start > part.control.start
            or entry.end < part.control.end
        ):
            raise ValueError("unknown rule or unsliced change")
    for rule in sorted(map(Rule.model_validate, rules), key=lambda r: (r.priority, r.key)):
        distinct(rule.accounts, "targets")
        distinct(rule.allowed, "owners")
        if (
            rule.key in ("protected", "pool")
            or rule.key in active
            or not rule.accounts
            or set(rule.accounts) - accounts
            or set(rule.allowed) - sellers
        ):
            raise ValueError("ambiguous rule or missing reference")
        active[rule.key] = rule
    for grant in map(ExceptionGrant.model_validate, grants):
        target = active.get(grant.rule)
        pair = (grant.rule, grant.account)
        if (
            not target
            or grant.decision != part.scope.decision
            or target.authority != grant.approved_by
            or grant.account not in target.accounts
            or grant.revision != target.revision
            or pair in waived
            or grant.start < target.start
            or grant.end > target.end
            or grant.available < target.available
        ):
            raise ValueError("invalid exception")
        waived.add(pair)
    result = {}
    for a in part.accounts:
        hard: dict[tuple[str, str], tuple[str, ...]] = {}
        preferences = []
        if a.protected and a.prior_owner:
            hard[("protected", part.scope.planner)] = (a.prior_owner,)
        if part.scope.pool:
            hard[("pool", part.scope.planner)] = part.scope.pool
        for r in active.values():
            if a.key in r.accounts and (r.key, a.key) not in waived:
                if r.hard:
                    hard[r.key, r.owner] = r.allowed
                else:
                    preferences.append(r.allowed)
        allowed = sellers.intersection(*hard.values())
        if not allowed:
            # Deletion yields an irreducible explanation, even with redundant locks.
            for key in sorted(hard):
                if not sellers.intersection(*(v for k, v in hard.items() if key != k)):
                    del hard[key]
        result[a.key] = Options(
            tuple(sorted(allowed)),
            tuple(preferences),
            () if allowed else tuple(sorted(hard)),
            a.key in part.scope.excluded or a.status == "house",
        )
    return result
