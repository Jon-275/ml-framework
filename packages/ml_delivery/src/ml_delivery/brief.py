"""Offline summaries built only from typed records and independently checked digests."""

from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from ml_contracts.base import canonical_digest
from ml_contracts.evidence_descriptor import EvidenceDescriptor
from ml_contracts.staging import Evidence, Score, batch_digest
from ml_framework.evidence import describe_assessment
from ml_framework.group_assessment import GroupReview

from .assessment import Assessment, Member, Plan, Prediction, _read, compare, inspect_result
from .demand_pilot import DemandPilot, verify_pilot
from .runner import runtime_digest


def _horizon(detail: EvidenceDescriptor) -> str:
    """Use exact units so different short windows do not print the same duration."""
    if detail.lead_us is None:
        return "not recorded"
    lo, hi = detail.lead_us
    for size, unit in [(86400000000, "days"), (3600000000, "hours"), (1000000, "seconds")]:
        if lo % size == hi % size == 0:
            return f"{lo // size} to {hi // size} {unit}"
    return f"{lo} to {hi} microseconds"


def _numbers(item: Assessment, detail: EvidenceDescriptor) -> str:
    """Show the frozen denominator and separate score units from sampling units."""
    draws = (
        "Usable and excluded draw counts unverified. Withhold inference."
        if detail.usable is None
        else f"{detail.usable:,} usable, {detail.excluded_draws} excluded draws."
    )
    return (
        f"{item.rows:,} of {item.rows:,} frozen observations. No frozen rows excluded. "
        f"{item.units:,} independent entities assumed. Each entity has equal weight. "
        f"Horizons {_horizon(detail)}.\n\n"
        f"Candidate loss {item.candidate_loss:.6g}. Reference loss {item.reference_loss:.6g}. "
        f"Gain {item.gain:.6g} ({detail.direction}, {detail.score_unit}). "
        f"One-sided 95% lower bound {item.lower_95:.6g}. "
        f"Paired entity bootstrap, {detail.interval}. "
        f"{detail.attempted:,} attempted, {draws}\n\n"
        f"Reference `{detail.baseline}`"
    )


def _section(workspace: Path, digest: str) -> tuple[EvidenceDescriptor, str]:
    """Inspect a single seal, then number groups without disclosing their names."""
    item = inspect_result(workspace, digest)
    plan = _read(workspace / "assessments" / "plans", item.plan_digest, Plan)
    detail = describe_assessment(plan, item)
    lines = [
        "Hold." if item.blockers or detail.usable is None else "Ready for independent review.",
        "",
        _numbers(item, detail),
        "",
        f"Metric {item.metric}. Input unit {item.unit}. Split {plan.split}. "
        f"Review time {plan.evaluation_time.isoformat()}. Required gain {plan.gain_required:g}.",
        f"Required rows {plan.min_rows:,}. Required independent units {plan.min_units:,}. "
        f"Minimum per required group {plan.min_group_units:,}.",
    ]
    reasons = {
        "insufficient rows",
        "insufficient independent units",
        "only one class",
        "gain not established",
    }
    for reason in item.blockers:
        if reason.startswith("insufficient group "):
            reason = "Group below minimum"
        elif reason not in reasons:
            reason = "Unrecognized blocker. Review the restricted record."
        lines.append("- " + reason)
    for index, (group, units) in enumerate(item.groups, 1):
        state = (
            "below minimum"
            if group in plan.required_groups and units < plan.min_group_units
            else "reported"
        )
        lines.append(f"- Group {index} has {units} entities ({state}).")
    lines += [
        "",
        f"Result `{digest}`",
        f"Plan `{item.plan_digest}`",
        f"Input `{plan.snapshot_digest}`",
        f"Panel `{item.panel_digest}`",
        f"Candidate `{detail.candidate}`",
    ]
    return detail, "\n".join(lines)


def audit_brief(workspace: Path, digest: str, previous: str | None = None) -> str:
    """Read sealed reports separately. Refuse incompatible histories before output."""
    detail, current = _section(workspace, digest)
    sections = [
        "# Comparison for review",
        "Historical evidence only. Operational use is not approved.",
        current,
    ]
    if previous is not None:
        if previous == digest:
            raise ValueError("a result cannot be its own previous comparison")
        prior, history = _section(workspace, previous)
        detail.check_history(prior)
        sections += [
            "## Other sealed report",
            "Separate historical panels. Differences in gain do not establish improvement.",
            history,
        ]
    return "\n\n".join(sections) + "\n"


def _demand_panel(pilot: DemandPilot) -> tuple[Plan, tuple[Prediction, ...]]:
    """Rebuild the original meter plan and observations for readback."""
    pilot = DemandPilot.model_validate(pilot)
    keys = {m.entity: f"meter{i}" for i, m in enumerate(pilot.meters)}
    members = tuple(
        Member(
            key=f"hour{i}",
            entity=keys[row.entity],
            group="meters",
            cutoff=row.forecast_origin,
            available=row.forecast_origin,
            outcome_at=row.target_time,
            mature_at=row.target_time,
        )
        for i, row in enumerate(pilot.rows)
    )
    plan = Plan(
        population=members,
        train_entities=tuple(keys.values()),
        evaluation_time=max(m.outcome_at for m in members),
        split="temporal",
        training_end=min(m.cutoff for m in members),
        metric="mae",
        unit="kw",
        model_digest=pilot.model_digest,
        reference_digest=pilot.reference_digest,
        snapshot_digest=pilot.source_digest,
        required_groups=("meters",),
        min_units=pilot.minimum_series,
        min_rows=24 * pilot.windows * pilot.minimum_series,
        min_group_units=pilot.minimum_series,
        gain_required=0.0,
        seed=7,
    )
    panel = tuple(
        Prediction(key=m.key, actual=r.actual, candidate=r.candidate, reference=r.reference)
        for m, r in zip(members, pilot.rows, strict=True)
    )
    return plan, panel


def demand_assessment(pilot: DemandPilot) -> Assessment:
    """Apply the common paired comparison to the historical demand panel."""
    return compare(*_demand_panel(pilot))


def demand_evidence(
    pilot: DemandPilot, expires: datetime, *, archive: Path | None = None
) -> tuple[Evidence, tuple[Score, ...]]:
    """Bind an eligible illustrative batch to the exact reviewed comparison for simulation."""
    verify_pilot(pilot, archive=archive)
    result = demand_assessment(pilot)
    rows = tuple(
        Score(
            key=r.entity,
            as_of=r.target_time,
            value=format(Decimal(str(r.candidate)), "f"),
            unit="kW",
        )
        for r in pilot.rows
    )
    evidence = Evidence(
        tenant="district",
        target="forecast",
        run_id="pilot-" + pilot.digest(),
        owner="analyst",
        purpose="meter-review",
        source_digest=pilot.source_digest,
        runtime_digest=runtime_digest(),
        model_digest=pilot.model_digest,
        policy_digest=pilot.policy_digest,
        reference_digest=pilot.reference_digest,
        assessment_digest=result.digest(),
        training_snapshot=pilot.source_digest,
        scoring_snapshot=pilot.panel_digest,
        lineage_digest=canonical_digest([pilot.digest(), result.plan_digest]),
        rows_digest=batch_digest(rows),
        eligible=not result.blockers and not pilot.blockers,
        valid_until=expires,
    )
    return evidence, rows


def portfolio(pilots: Sequence[DemandPilot]) -> str:
    """Summarize historical demand comparisons without exporting any meter keys."""
    if not pilots:
        raise ValueError("no demand reviews")
    lines = [
        "# Day-ahead electricity demand",
        "",
        "Historical comparisons only. No deployment approved.",
    ]
    for pilot in pilots:
        plan, panel = _demand_panel(pilot)
        result = compare(plan, panel)
        lines += [
            "",
            f"## {pilot.source}",
            "",
            "Reference is the same hour yesterday. Candidate is the same hour last week. "
            "Loss is mean absolute error in kW, weighted equally across meters.",
            "",
            _numbers(result, describe_assessment(plan, result)),
            f"Excluded {len(pilot.excluded)} meters with zero scale. "
            f"Reserved {pilot.audit_rows_reserved} audit rows.",
        ]
        reasons = (*pilot.blockers, *result.blockers)
        lines.append("Hold. " + ", ".join(reasons) if reasons else "Ready for independent review.")
        lines.append(f"Panel `{pilot.panel_digest}`. Result `{result.digest()}`.")
    return "\n".join(lines) + "\n"


def group_brief(review: GroupReview) -> str:
    """Summarize a computed group safeguard for human review only."""
    lines = ["Group safeguards have no activation authority."]
    limits = dict(review.policy.limits)
    for group in review.report.groups:
        limit = str(limits[group.name]) if group.name in limits else "undeclared"
        gain = "unknown" if group.gain is None else str(group.gain)
        lines.append(
            f"{group.name} — {group.units} units, {group.rows} rows, "
            f"{len(group.excluded_keys)} excluded, gain {gain}, harm limit {limit}."
        )
    if review.blockers:
        lines.append("Withhold. " + ". ".join(review.blockers) + ".")
    else:
        lines.append("No declared limit exceeded in this comparison.")
    return "\n".join(lines) + "\n"
