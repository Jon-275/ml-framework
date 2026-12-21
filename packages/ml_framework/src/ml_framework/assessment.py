"""Repeatable comparisons of matched predictions. No storage, audit seal or release authority."""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime, timedelta
from statistics import fmean
from typing import Annotated, Literal, Self

import numpy as np
from ml_contracts.analysis import Measures
from ml_contracts.base import Contract, Digest, Identifier, PositiveInt, canonical_digest, distinct
from ml_contracts.workflow import Evaluation
from pydantic import Field, TypeAdapter, model_validator

from .timestamps import EvidenceTime

__all__ = ["Assessment", "Member", "Plan", "Prediction", "compare", "example", "inspect_report"]


class Member(Contract):
    """An expected observation. Availability must be known at prediction time."""

    key: Identifier
    entity: Identifier
    group: Identifier
    cutoff: EvidenceTime
    available: EvidenceTime
    outcome_at: EvidenceTime
    mature_at: EvidenceTime

    def observation(self) -> tuple[str, datetime, datetime]:
        """Identify one outcome across aliases, offsets, groups and policy revisions."""
        return self.entity, self.cutoff.astimezone(UTC), self.outcome_at.astimezone(UTC)


class Plan(Contract):
    """Freeze the method, reference, input identity and required groups before fitting."""

    population: tuple[Member, ...]
    train_entities: tuple[Identifier, ...]
    evaluation_time: EvidenceTime
    split: Literal["entity", "temporal"]
    training_end: EvidenceTime
    metric: Literal["brier", "mae"]
    unit: Identifier
    model_digest: Digest
    reference_digest: Digest
    snapshot_digest: Digest
    required_groups: tuple[Identifier, ...]
    min_units: Annotated[int, Field(ge=2)]
    min_rows: PositiveInt
    min_group_units: PositiveInt
    gain_required: Annotated[float, Field(ge=0)]
    seed: Annotated[int, Field(ge=0)]
    draws: Annotated[int, Field(ge=500, le=10000)] = 1000

    @model_validator(mode="after")
    def check(self) -> Self:
        """Refuse invalid history, ambiguous keys and unavailable features."""
        if not self.population or not self.required_groups or not self.train_entities:
            raise ValueError("missing population, groups or training identities")
        distinct(tuple(m.key for m in self.population), "observation keys")
        distinct(self.required_groups, "groups")
        training = set(self.train_entities)
        start = self.training_end.astimezone(UTC)
        end = self.evaluation_time.astimezone(UTC)
        seen: set[tuple[str, datetime, datetime]] = set()
        for row in self.population:
            identity = row.observation()
            if identity in seen:
                raise ValueError("duplicate entity, cutoff and outcome")
            seen.add(identity)
            _, cutoff, outcome = identity
            if self.split == "entity" and row.entity in training:
                raise ValueError("entity crosses a prohibited split")
            if start > cutoff or row.available.astimezone(UTC) > cutoff:
                raise ValueError("future data in audit features or training set")
            if not cutoff < outcome <= row.mature_at.astimezone(UTC) <= end:
                raise ValueError("outcome window is invalid or immature")
        if self.metric == "brier" and self.unit != "probability":
            raise ValueError("Brier score requires probabilities")
        return self


class Prediction(Contract):
    """Candidate and reference must address exactly the same observation."""

    key: Identifier
    actual: float
    candidate: float
    reference: float


class Assessment(Contract):
    """Positive gain means the candidate reduced loss. No operational authority."""

    plan_digest: Digest
    panel_digest: Digest
    metric: Literal["brier", "mae"]
    unit: Identifier
    rows: PositiveInt
    units: PositiveInt
    groups: tuple[tuple[Identifier, int], ...]
    candidate_loss: float
    reference_loss: float
    gain: float
    lower_95: float
    blockers: tuple[str, ...]


def _paired_loss(plan: Plan, row: Prediction) -> tuple[float, float]:
    """Use the same units and label checks for overall and within-group losses."""
    if plan.metric == "brier" and (
        row.actual not in (0, 1) or not 0 <= row.candidate <= 1 or not 0 <= row.reference <= 1
    ):
        raise ValueError("invalid label or probability")
    power = 2 if plan.metric == "brier" else 1
    return abs(row.candidate - row.actual) ** power, abs(row.reference - row.actual) ** power


def compare(plan: Plan, rows: tuple[Prediction, ...]) -> Assessment:
    """Compare losses using equal entity weights and a paired entity bootstrap."""
    plan = Plan.model_validate(plan)
    values = {r.key: r for r in map(Prediction.model_validate, rows)}
    if len(rows) != len(values) or set(values) != {m.key for m in plan.population}:
        raise ValueError("audit rows must match the entire frozen panel exactly once")
    groups: dict[str, set[str]] = defaultdict(set)
    losses: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for member in plan.population:
        row = values[member.key]
        groups[member.group].add(member.entity)
        losses[member.entity].append(_paired_loss(plan, row))
    cand, ref = np.array([np.mean(losses[k], axis=0) for k in sorted(losses)]).T
    gain = ref - cand
    rng = np.random.default_rng(plan.seed)
    # Keep the original RNG stream and the mean over a complete entity draw.
    # At most 65,536 sampled values per batch, or a single wider draw.
    batch = max(1, 65_536 // len(gain))
    bounds = np.empty(plan.draws)
    for offset in range(0, plan.draws, batch):
        chunk = bounds[offset : offset + batch]
        chunk[:] = rng.choice(gain, size=(len(chunk), len(gain))).mean(axis=1)
    lower = float(np.quantile(bounds, 0.05, method="lower"))
    blockers = []
    if len(rows) < plan.min_rows:
        blockers.append("insufficient rows")
    if len(losses) < plan.min_units:
        blockers.append("insufficient independent units")
    if plan.metric == "brier" and len({x.actual for x in rows}) < 2:
        blockers.append("only one class")
    for group in plan.required_groups:
        if len(groups[group]) < plan.min_group_units:
            blockers.append("insufficient group " + group)
    if lower <= 0 or lower < plan.gain_required:
        blockers.append("gain not established")
    return Assessment(
        plan_digest=plan.digest(),
        # Prediction contains only validated JSON scalars and no omittable fields.
        # Preserve each contract digest without serializing and parsing it again.
        panel_digest=canonical_digest(
            {k: canonical_digest(r.model_dump(mode="json")) for k, r in values.items()}
        ),
        metric=plan.metric,
        unit=plan.unit,
        rows=len(rows),
        units=len(losses),
        groups=tuple((g, len(groups[g])) for g in sorted(groups)),
        candidate_loss=fmean(cand),
        reference_loss=fmean(ref),
        gain=fmean(gain),
        lower_95=lower,
        blockers=tuple(blockers),
    )


def inspect_report(plan: Plan, rows: tuple[Prediction, ...], expected_digest: str) -> Assessment:
    """Replay a development panel against a separately retained assessment digest.

    Raise ValueError for invalid inputs or a changed result. This checks the entire
    calculation, including blockers. It cannot establish provenance or an audit seal.
    """
    TypeAdapter(Digest).validate_python(expected_digest, strict=True)
    result = compare(plan, rows)
    if result.digest() != expected_digest:
        raise ValueError("assessment digest mismatch")
    return result


def example() -> tuple[Plan, tuple[Prediction, ...]]:
    """A small synthetic example with repeated observations per independent unit."""
    t = datetime(2025, 1, 1, tzinfo=UTC)
    members = tuple(
        Member(
            key=f"row{i}",
            entity=f"unit{i % 6}",
            group="all",
            cutoff=t,
            available=t,
            outcome_at=t + timedelta(days=i + 1),
            mature_at=t + timedelta(days=i + 2),
        )
        for i in range(12)
    )
    plan = Plan(
        population=members,
        train_entities=("previous",),
        split="entity",
        training_end=t,
        evaluation_time=t + timedelta(days=20),
        metric="brier",
        unit="probability",
        model_digest=canonical_digest("demo"),
        reference_digest=canonical_digest("base"),
        snapshot_digest=canonical_digest("fixture"),
        required_groups=("all",),
        min_units=5,
        min_rows=10,
        min_group_units=3,
        gain_required=0.01,
        seed=7,
    )
    return plan, tuple(
        Prediction(key=m.key, actual=float(i % 2), candidate=0.85 if i % 2 else 0.15, reference=0.5)
        for i, m in enumerate(members)
    )


def compare_panel(plan: Plan, rows: tuple[Prediction, ...]) -> Assessment:
    """Compare a complete supplied panel using frozen identities and equal unit weights."""
    if plan.model_digest == plan.reference_digest:
        raise ValueError("distinct prediction methods required")
    return compare(plan, rows)


def compare_rankings(
    left: bytes, right: bytes, *, config_id: str, candidate: str, reference: str, rule: Evaluation
) -> Measures:
    """Align two precomputed validation panels. Preserve exact keys, labels and units."""
    from dataclasses import replace

    from ml_contracts.promotion import workflow_seed

    from .promotion_evidence import _aligned, _measurement, _Panel

    if candidate == reference or rule.primary != "roc_auc" or rule.seed != "evidence_digest":
        raise ValueError("distinct fixed ranking models required")
    a, b = _Panel.model_validate_json(left), _Panel.model_validate_json(right)
    aligned = _aligned(a, rule)
    _aligned(b, rule)
    indexed = {r.key: r for r in b.rows}
    if (
        a.counts != b.counts
        or len(a.rows) != len(b.rows)
        or any(
            r.key not in indexed
            or (r.label, r.unit, r.partition)
            != (indexed[r.key].label, indexed[r.key].unit, indexed[r.key].partition)
            for r in a.rows
        )
    ):
        raise ValueError("mismatched prediction panels")
    values = np.array(
        [indexed[r.key].candidate for r in a.rows if r.partition == "validation"], dtype=np.float64
    )
    matched = replace(aligned, baseline=values)
    digest = canonical_digest(
        [
            "saved-rankings",
            [
                [r.key, r.unit, r.label, r.candidate, indexed[r.key].candidate]
                for r in a.rows
                if r.partition == "validation"
            ],
        ]
    )
    seed = workflow_seed(digest, rule.digest())
    metrics = tuple(
        _measurement(m, matched, rule, seed, digest) for m in (rule.primary, *rule.secondary)
    )
    return Measures(
        panel_digest=digest,
        rule_digest=rule.digest(),
        candidate_digest=candidate,
        reference_digest=reference,
        config_id=config_id,
        metrics=metrics,
        train=a.counts.train,
        validation=a.counts.validation,
        audit=a.counts.audit,
        purged=a.counts.purged,
    )
