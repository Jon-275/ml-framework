"""Diagnostic controls for one frozen period. Neither certifies feasibility."""

from dataclasses import dataclass

from .inputs import Account, Slice, Variant
from .rules import ExceptionGrant, Rule, evaluate

type Row = tuple[str, str | None, str | None]


@dataclass(frozen=True)
class Ledger:
    """Rows list account, territory, primary. A missing primary is queued."""

    inputs: str
    rows: tuple[Row, ...]
    policy: tuple[tuple[str, str], ...]
    variant: Variant
    values: tuple[tuple[str, int | None], ...]


def _buckets(part: Slice, a: Account) -> list[tuple[str | None, tuple[str, ...]]]:
    """Respect locked membership and the explicitly declared direct pool."""
    if part.scope.mode == "direct":
        return [(a.prior_territory, part.scope.pool)]
    return [
        (t.key, t.staff)
        for t in part.territories
        if (
            t.key == a.prior_territory
            if part.scope.mode == "fixed"
            else t.bucket in (a.geography, a.segment)
        )
    ]


def compare(
    part: Slice,
    rules: tuple[Rule, ...] = (),
    grants: tuple[ExceptionGrant, ...] = (),
    *,
    variant: Variant = "central",
) -> tuple[Ledger, Ledger]:
    """Replay prior rows verbatim, then assign by residual minutes with stable ties."""
    options = evaluate(part, rules, grants)
    policy = tuple(
        sorted([(r.key, r.digest()) for r in rules] + [(g.rule, g.digest()) for g in grants])
    )
    binding = part.digest()
    values = tuple((a.key, a.estimate(variant)) for a in part.accounts)
    prior = Ledger(
        binding,
        tuple((a.key, a.prior_territory, a.prior_owner) for a in part.accounts),
        policy,
        variant,
        values,
    )
    remaining = {s.key: s.capacity for s in part.sellers if s.eligible and s.capacity is not None}
    trial: list[Row] = []
    for a in part.accounts:
        book = a.prior_territory if part.scope.mode in ("fixed", "direct") else None
        owner = None
        if (
            not options[a.key].excluded
            and a.status not in ("house", "pending", "unknown")
            and a.minutes is not None
        ):
            for territory, staff in _buckets(part, a):
                choices = [
                    (options[a.key].penalties(x), -remaining[x], x)
                    for x in staff
                    if x in remaining and remaining[x] >= a.minutes and x in options[a.key].allowed
                ]
                if choices:
                    book = territory
                    _, _, owner = min(choices)
                    remaining[owner] -= a.minutes
                    break
        trial.append((a.key, book, owner))
    return prior, Ledger(binding, tuple(trial), policy, variant, values)
