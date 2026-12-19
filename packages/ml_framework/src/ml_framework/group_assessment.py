"""Describe group safeguards without changing a sealed assessment."""

from collections import defaultdict
from statistics import fmean

from ml_contracts.base import Contract, Digest, Identifier

from .assessment import Assessment, Member, Plan, Prediction, _paired_loss, compare


class GroupLoss(Contract):
    """One group's observed rows and equally weighted entity means."""

    name: Identifier
    rows: int
    units: int
    excluded_keys: tuple[str, ...]
    candidate_loss: float | None
    reference_loss: float | None
    gain: float | None
    reasons: tuple[str, ...]


class GroupReport(Contract):
    """Distinct counts span groups. An incomplete panel has no overall assessment."""

    plan_digest: Digest
    assessment: Assessment | None
    units: int
    overlapping_units: int
    excluded_keys: tuple[str, ...]
    groups: tuple[GroupLoss, ...]


def describe_groups(
    plan: Plan, rows: tuple[Prediction, ...], *, independent: bool = False
) -> GroupReport:
    """Describe every required or observed group, including exclusions and ambiguity.

    Confirm independence only when the design supports it. Counts refer to
    observed outcomes. Membership conflicts use the entire frozen roster.
    """
    plan = Plan.model_validate(plan)
    values = {r.key: r for r in map(Prediction.model_validate, rows)}
    roster = {m.key for m in plan.population}
    if len(values) != len(rows) or values.keys() - roster:
        raise ValueError("unexpected or repeated group observation")
    missing = roster - values.keys()
    members: dict[str, list[Member]] = defaultdict(list)
    membership: dict[str, set[str]] = defaultdict(set)
    observed = set()
    for member in plan.population:
        members[member.group].append(member)
        membership[member.entity].add(member.group)
        if member.key in values:
            observed.add(member.entity)
    overlap = {entity for entity, names in membership.items() if len(names) > 1}
    groups = []
    for name in sorted(set(plan.required_groups) | members.keys()):
        losses: dict[str, list[tuple[float, float]]] = defaultdict(list)
        excluded = []
        for member in members[name]:
            if member.key in missing:
                excluded.append(member.key)
            else:
                losses[member.entity].append(_paired_loss(plan, values[member.key]))
        reasons = []
        if not members[name]:
            reasons.append("absent")
        elif len(losses) < plan.min_group_units:
            reasons.append("insufficient units")
        if excluded:
            reasons.append("missing outcomes")
        if any(m.entity in overlap for m in members[name]):
            reasons.append("overlapping units")
        if independent is not True:
            reasons.append("independence unconfirmed")
        candidate = [fmean(c for c, _ in pairs) for pairs in losses.values()]
        reference = [fmean(r for _, r in pairs) for pairs in losses.values()]
        groups.append(
            GroupLoss(
                name=name,
                rows=len(members[name]) - len(excluded),
                units=len(losses),
                excluded_keys=tuple(sorted(excluded)),
                reasons=tuple(reasons),
                candidate_loss=fmean(candidate) if losses else None,
                reference_loss=fmean(reference) if losses else None,
                gain=fmean(r - c for r, c in zip(reference, candidate, strict=True))
                if losses
                else None,
            )
        )
    return GroupReport(
        plan_digest=plan.digest(),
        assessment=None if missing else compare(plan, rows),
        units=len(observed),
        overlapping_units=len(overlap),
        excluded_keys=tuple(sorted(missing)),
        groups=tuple(groups),
    )
