"""Derive review metadata without changing a calculation, audit claim or decision."""

import math
import sys
from collections import defaultdict
from datetime import UTC, timedelta
from typing import Literal

from ml_contracts.base import canonical_digest
from ml_contracts.evidence_descriptor import EvidenceDescriptor
from ml_contracts.forecast_evidence import ForecastEvaluationRecord
from ml_contracts.promotion import Evidence, PromotionDecision, PromotionPolicy, assess_candidate
from pydantic import JsonValue

from .assessment import Assessment, Plan, Prediction, inspect_report


def frozen_panel(
    plan: Plan,
    rows: tuple[Prediction, ...],
    *,
    expected_plan: str,
    expected_panel: str,
    primary_endpoints: tuple[tuple[str, str], ...],
) -> tuple[Prediction, ...]:
    """Check one development replay before scoring and return rows in roster order.

    Supply separately retained plan and panel digests and every proposed primary
    (metric, weighting) pair. Only the plan's equal-entity endpoint is supported.
    A changed design, changed prediction or incomplete roster raises ValueError.
    This checks supplied inputs only. It cannot certify their origin or count prior looks.
    """
    plan = Plan.model_validate(plan)
    if primary_endpoints != ((plan.metric, "entity"),):
        raise ValueError("expected one primary assessment endpoint")
    if plan.digest() != expected_plan:
        raise ValueError("frozen plan mismatch")
    values = {row.key: row for row in map(Prediction.model_validate, rows)}
    if len(values) != len(rows) or values.keys() != {m.key for m in plan.population}:
        raise ValueError("each frozen observation must occur exactly once")
    if canonical_digest({key: row.digest() for key, row in values.items()}) != expected_panel:
        raise ValueError("frozen panel mismatch")
    return tuple(values[m.key] for m in plan.population)


def describe_assessment(plan: Plan, result: Assessment) -> EvidenceDescriptor:
    """Describe a checked receipt. The caller must separately verify its origin or seal."""
    plan = Plan.model_validate(plan)
    result = Assessment.model_validate(result)
    histories: dict[str, list[str]] = defaultdict(list)
    groups: dict[str, set[str]] = defaultdict(set)
    leads = []
    for member in plan.population:
        entity, start, end = member.observation()
        lead = (end - start) // timedelta(microseconds=1)
        leads.append(lead)
        histories[entity].append(canonical_digest([member.group, lead]))
        groups[member.group].add(entity)
    for group in plan.required_groups:
        groups.setdefault(group, set())
    if (
        result.plan_digest != plan.digest()
        or result.metric != plan.metric
        or result.unit != plan.unit
        or result.rows != len(leads)
        or result.units != len(histories)
        or result.groups != tuple((g, len(groups[g])) for g in sorted(groups))
    ):
        raise ValueError("assessment differs from its plan")
    # Preserve within-entity lead allocation while allowing separate periods.
    design = plan.model_dump(
        mode="json",
        include={"split", "min_units", "min_rows", "min_group_units", "gain_required", "seed"},
    )
    design["groups"] = sorted(plan.required_groups)
    design["histories"] = sorted(sorted(values) for values in histories.values())
    # Losses are nonnegative. Even repeating the largest entity in every slot
    # sums at most n² times the larger mean, with headroom for rounding.
    safe = max(result.candidate_loss, result.reference_loss) < sys.float_info.max / (
        4 * result.units**2
    )
    return EvidenceDescriptor(
        method="assessment",
        result=result.digest(),
        plan=result.plan_digest,
        candidate=plan.model_digest,
        baseline=plan.reference_digest,
        panel=result.panel_digest,
        metric=result.metric,
        unit=result.unit,
        sampling="entity",
        rows=result.rows,
        units=result.units,
        lead_us=(min(leads), max(leads)),
        alpha=0.05,
        attempted=plan.draws,
        usable=plan.draws if safe else None,
        design=canonical_digest(design),
    )


def describe_panel(
    plan: Plan, rows: tuple[Prediction, ...], expected_digest: str
) -> EvidenceDescriptor:
    """Replay development data and bind the pairing independently of candidate predictions."""
    plan = Plan.model_validate(plan)
    rows = tuple(Prediction.model_validate(r) for r in rows)
    result = inspect_report(plan, rows, expected_digest)
    values = {r.key: r for r in rows}
    members: dict[str, JsonValue] = {}
    for member in plan.population:
        entity, start, end = member.observation()
        row = values[member.key]
        members[member.key] = canonical_digest(
            [
                entity,
                member.group,
                start.isoformat(),
                end.isoformat(),
                member.available.astimezone(UTC).isoformat(),
                member.mature_at.astimezone(UTC).isoformat(),
                row.actual,
                row.reference,
            ]
        )
    basis = canonical_digest(
        {
            "snapshot": plan.snapshot_digest,
            "members": members,
            "training": [key for key in sorted(plan.train_entities)],
            "cutoff": plan.training_end.astimezone(UTC).isoformat(),
            "review": plan.evaluation_time.astimezone(UTC).isoformat(),
        }
    )
    return describe_assessment(plan, result).model_copy(update={"matched_basis": basis})


def describe_promotion(
    policy: PromotionPolicy,
    candidate: Evidence,
    reference: Evidence,
    decision: PromotionDecision,
    *,
    sampling: Literal["entity", "row", "unknown"] = "unknown",
    usable: int | None = None,
    horizon_days: int | None = None,
    unit: str | None = None,
) -> EvidenceDescriptor:
    """Check linked evaluations and describe an existing gain. Only supply recorded metadata.

    A tabular receipt alone cannot establish its sampling unit or horizon.
    Missing gain evidence has no interval to describe.
    """
    policy = PromotionPolicy.model_validate(policy)
    decision = PromotionDecision.model_validate(decision)
    candidate = type(candidate).model_validate(candidate)
    reference = type(reference).model_validate(reference)
    gain = decision.gain
    if (
        not gain
        or policy.mode != "automatic"
        or decision.reason in ("incomparable_evidence", "failed_checks")
    ):
        raise ValueError("no comparable promotion gain")
    rebuilt = assess_candidate(
        policy, candidate, reference, decided_at=decision.decided_at, gain=gain
    )
    difference = candidate.score - reference.score
    expected = difference if policy.direction == "maximize" else -difference
    # Mean paired losses can retain low bits lost in subtracting two large mean scores.
    tolerance = 8 * math.ulp(max(candidate.score, reference.score))
    if decision != rebuilt or not math.isclose(
        gain.gain, expected, abs_tol=tolerance, rel_tol=1e-12
    ):
        raise ValueError("decision differs from the recorded evidence")
    lead = None
    excluded = None
    if isinstance(candidate, ForecastEvaluationRecord):
        if (
            sampling != "unknown"
            or gain.units != len(candidate.folds[0].series)
            or horizon_days is not None
        ):
            raise ValueError("invalid series evidence")
        excluded = len(candidate.excluded_zero_scale_series)
    elif horizon_days is not None:
        if type(horizon_days) is not int or horizon_days <= 0:
            raise ValueError("invalid horizon")
        duration = horizon_days * 86400000000
        lead = (duration, duration)
    return EvidenceDescriptor(
        method="promotion",
        result=decision.digest(),
        plan=policy.digest(),
        candidate=candidate.artifact_sha256,
        baseline=reference.artifact_sha256,
        panel=candidate.panel_digest,
        metric=gain.metric,
        unit=unit,
        sampling="series" if excluded is not None else sampling,
        rows=candidate.predicted_rows,
        units=gain.units,
        events=gain.events,
        lead_us=lead,
        alpha=gain.alpha,
        attempted=gain.resamples,
        usable=usable,
        zero_scale_series=excluded,
    )
