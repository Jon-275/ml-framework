"""Describe group safeguards without changing a sealed assessment."""

from collections import defaultdict
from fractions import Fraction
from statistics import fmean, mean
from typing import Annotated

from ml_contracts.base import Contract, Digest, Identifier
from pydantic import Field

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
    return _summarize(plan, rows, independent)[0]


def _summarize(
    plan: Plan, rows: tuple[Prediction, ...], independent: bool
) -> tuple[GroupReport, dict[str, Fraction]]:
    """Retain exact paired differences until the policy comparison is complete."""
    gains: dict[str, Fraction] = {}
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
        paired: dict[str, list[Fraction]] = defaultdict(list)
        excluded = []
        for member in members[name]:
            if member.key in missing:
                excluded.append(member.key)
            else:
                row = values[member.key]
                losses[member.entity].append(_paired_loss(plan, row))
                # Subtract before averaging. Rounding two large means separately
                # could hide a loss in the smaller observations of the same unit.
                actual = Fraction(row.actual)
                power = 2 if plan.metric == "brier" else 1
                delta = (
                    abs(Fraction(row.reference) - actual) ** power
                    - abs(Fraction(row.candidate) - actual) ** power
                )
                paired[member.entity].append(delta)
        if paired:
            gains[name] = mean(mean(deltas) for deltas in paired.values())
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
                gain=float(gains[name]) if paired else None,
            )
        )
    return GroupReport(
        plan_digest=plan.digest(),
        assessment=None if missing else compare(plan, rows),
        units=len(observed),
        overlapping_units=len(overlap),
        excluded_keys=tuple(sorted(missing)),
        groups=tuple(groups),
    ), gains


class GroupPolicy(Contract):
    """Freeze a maximum tolerated loss increase for each required group before fitting."""

    plan_digest: Digest
    independent: bool
    limits: tuple[tuple[Identifier, Annotated[float, Field(ge=0)]], ...]


class GroupReview(Contract):
    """A safeguard for a single comparison with no operational authority."""

    report: GroupReport
    policy: GroupPolicy
    looks: int
    blockers: tuple[str, ...]


def review_groups(
    plan: Plan,
    rows: tuple[Prediction, ...],
    policy: GroupPolicy,
    expected_policy: Digest,
    expected_assessment: Digest,
    *,
    looks: int,
) -> GroupReview:
    """Check the retained policy and assessment, withholding on repeated looks.

    The caller must retain independent digests and account for all prior looks.
    The observed effect is descriptive. It gives no family-wide confidence bound.
    """
    policy = GroupPolicy.model_validate(policy)
    if policy.digest() != expected_policy or policy.plan_digest != plan.digest():
        raise ValueError("group policy or plan differs from the frozen comparison")
    limits = dict(policy.limits)
    if len(limits) != len(policy.limits) or limits.keys() != set(plan.required_groups):
        raise ValueError("declare one harm limit per required group")
    report, gains = _summarize(plan, rows, policy.independent)
    if report.assessment is None or report.assessment.digest() != expected_assessment:
        raise ValueError("group review needs a complete matching assessment")
    blockers = list(report.assessment.blockers)
    if type(looks) is not int or looks < 1:
        raise ValueError("declare the number of looks")
    if looks != 1:
        blockers.append("multiple looks require a separate design")
    for group in report.groups:
        if group.name in limits:
            blockers.extend(f"{group.name} {reason}" for reason in group.reasons)
            if group.name in gains and gains[group.name] < -limits[group.name]:
                blockers.append(f"{group.name} harm exceeds limit")
    return GroupReview(report=report, policy=policy, looks=looks, blockers=tuple(blockers))
