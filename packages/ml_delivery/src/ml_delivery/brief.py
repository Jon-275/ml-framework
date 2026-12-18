"""Offline summaries built only from typed records and independently checked digests."""

from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from ml_contracts.base import canonical_digest
from ml_contracts.staging import Evidence, Score, batch_digest

from .assessment import Assessment, Member, Plan, Prediction, _read, compare, inspect_result
from .demand_pilot import DemandPilot, verify_pilot
from .runner import runtime_digest


def _numbers(item: Assessment) -> str:
    """Surface every blocker without printing private group labels."""
    return (
        f"{item.rows:,} observations from {item.units:,} independent units.\n\n"
        f"Candidate loss {item.candidate_loss:.6g}. Reference loss {item.reference_loss:.6g}. "
        f"Gain {item.gain:.6g}. One-sided 95% lower bound {item.lower_95:.6g}."
    )


def audit_brief(workspace: Path, digest: str, previous: str | None = None) -> str:
    """Render a deterministic review with the recorded denominator and lineage."""
    item = inspect_result(workspace, digest)
    plan = _read(workspace / "assessments" / "plans", item.plan_digest, Plan)
    lines = [
        "# Comparison for review",
        "",
        "Historical evidence only. Operational use is not approved.",
        "",
        "Hold." if item.blockers else "Ready for independent review.",
        "",
        _numbers(item),
    ]
    if previous:
        prior = inspect_result(workspace, previous)
        p = _read(workspace / "assessments" / "plans", prior.plan_digest, Plan)
        if (prior.metric, prior.unit, p.reference_digest) != (
            item.metric,
            item.unit,
            plan.reference_digest,
        ):
            raise ValueError("previous comparison uses a different metric, unit or reference")
        lines += [
            "",
            f"Previous result `{previous}` had gain {prior.gain:.6g}.",
            f"Blockers changed from {len(prior.blockers)} to {len(item.blockers)}.",
        ]
    for blocker in item.blockers:
        lines.append(
            "- " + ("Group below minimum" if blocker.startswith("insufficient group ") else blocker)
        )
    lines += [
        "",
        "## Evidence",
        "",
        f"Metric {item.metric}. Unit {item.unit}.",
        f"Paired resamples {plan.draws:,}. Required gain {plan.gain_required:g}.",
        f"Required rows {plan.min_rows:,}. Required independent units {plan.min_units:,}.",
        "The entire declared panel was evaluated. No rows were dropped.",
    ]
    for index, (group, units) in enumerate(item.groups, 1):
        state = (
            "below minimum"
            if group in plan.required_groups and units < plan.min_group_units
            else "reported"
        )
        lines.append(f"- Group {index} has {units} independent units ({state}).")
    lines += [
        "",
        f"Result `{digest}`",
        f"Plan `{item.plan_digest}`",
        f"Input `{plan.snapshot_digest}`",
        f"Panel `{item.panel_digest}`",
        f"Reference `{plan.reference_digest}`",
    ]
    return "\n".join(lines) + "\n"


def demand_assessment(pilot: DemandPilot) -> Assessment:
    """Apply the common paired comparison to the historical demand panel."""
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
    return compare(plan, panel)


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
        result = demand_assessment(pilot)
        lines += [
            "",
            f"## {pilot.source}",
            "",
            "Compare the same hour last week with the same hour yesterday. "
            "Loss is mean absolute error in kW, weighted equally across meters.",
            "",
            _numbers(result),
            f"Excluded {len(pilot.excluded)} meters with zero scale. "
            f"Reserved {pilot.audit_rows_reserved} audit rows.",
        ]
        reasons = (*pilot.blockers, *result.blockers)
        lines.append("Hold. " + ", ".join(reasons) if reasons else "Ready for independent review.")
        lines.append(f"Panel `{pilot.panel_digest}`. Result `{result.digest()}`.")
    return "\n".join(lines) + "\n"
