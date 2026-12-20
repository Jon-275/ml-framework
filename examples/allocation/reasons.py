"""Private account reasons and a separate count-only summary."""

from collections import Counter
from dataclasses import dataclass
from datetime import datetime

from .joint import Result, Scenario


@dataclass(frozen=True)
class Reason:
    """One decision. All identifiers, alternatives and slack stay in restricted output."""

    account: str
    start: datetime
    end: datetime
    old_book: str | None
    book: str | None
    old_owner: str | None
    owner: str | None
    action: str
    rules: tuple[str, ...]
    exceptions: tuple[str, ...]
    remaining: int | None
    alternatives: tuple[tuple[str, str], ...]
    conflict: tuple[tuple[str, str, str], ...]


def explain(s: Scenario, result: Result) -> tuple[Reason, ...]:
    """Explain each move, retained site, entry, exclusion and unresolved owner."""
    graph = result.market
    owners = dict(result.rows)
    loads = dict(result.coverage.loads)
    books = result.layout.accounts
    remaining = {
        x.key: x.capacity - loads[x.key] if x.capacity is not None else None for x in s.part.sellers
    }
    waived = {(g.rule, g.account) for g in s.grants}
    # A lock can be compatible at each site but impossible across a family.
    conflicts: dict[str, tuple[tuple[str, str, str], ...]] = {}
    sites = {a.key: a for a in s.part.accounts}
    for family in graph.families():
        constraints = {
            (k, r.key, r.owner): r.allowed
            for k in family
            for r in s.rules
            if r.hard and k in r.accounts and (r.key, k) not in waived
        }
        for k in family:
            a = sites[k]
            if a.protected and a.prior_owner:
                constraints[k, "protected", s.part.scope.planner] = (a.prior_owner,)
        if not set(remaining).intersection(*constraints.values()):
            for item in sorted(constraints):
                if not set(remaining).intersection(
                    *(v for key, v in constraints.items() if key != item)
                ):
                    del constraints[item]
            for key in family:
                conflicts[key] = tuple(sorted(constraints))
    reasons = []
    for a in s.part.accounts:
        k = a.key
        x = owners[k]
        if k in graph.excluded:
            action = "excluded"
        elif x is None:
            action = "queued"
        elif a.prior_owner is None:
            action = "entry"
        else:
            action = "retained" if x == a.prior_owner else "transferred"
        alternatives = []
        for other, slack in remaining.items():
            if other == x:
                continue
            if k in graph.excluded:
                why = "excluded"
            elif other not in graph.options[k].allowed:
                why = "rule"
            elif slack is None or (not slack and not loads[other] and a.minutes != 0):
                why = "unavailable"
            elif a.minutes is None or a.status in ("unknown", "pending"):
                why = "unresolved"
            elif other not in result.layout.coverage[books[k]]:
                why = "outside staff"
            elif other not in graph.allowed[k]:
                why = "ineligible"
            elif slack is None or slack < a.minutes:
                why = "capacity"
            elif (
                s.max_moves is not None
                and result.moves >= s.max_moves
                and a.prior_owner not in (None, other)
            ):
                why = "movement limit"
            else:
                why = "alternative under joint constraints"
            alternatives.append((other, why))
        applied = [r.key for r in s.rules if k in r.accounts and (r.key, k) not in waived]
        if a.protected:
            applied.append("protected")
        exceptions = [rule for rule, account in waived if account == k]
        exceptions.extend(w.rule for w in s.graph.waivers if w.account == k)
        reasons.append(
            Reason(
                k,
                s.part.control.start,
                s.part.control.end,
                a.prior_territory,
                books.get(k),
                a.prior_owner,
                x,
                action,
                tuple(sorted(applied)),
                tuple(sorted(exceptions)),
                remaining[x] if x else None,
                tuple(alternatives),
                conflicts.get(k, ()),
            )
        )
    return tuple(reasons)


def summary(details: tuple[Reason, ...]) -> dict[str, int]:
    """Withhold action cells below five, retaining their combined count."""
    counts = Counter(d.action for d in details)
    return {k: v for k, v in counts.items() if v >= 5} | {
        "suppressed": sum(v for v in counts.values() if v < 5)
    }
