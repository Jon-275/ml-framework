"""Audit fixed historical lists without reallocating slots when outcomes are unknown."""

from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Literal

from ml_contracts.base import Contract, Digest, Identifier, PositiveInt, canonical_digest, distinct
from ml_framework.history import Time
from pydantic import ConfigDict, Field, TypeAdapter

from .assessment import _read
from .business_baseline import Metrics, Outcome, Selection, _List, _metrics, _rank


class _Private(Contract):
    """Hide submitted values in formatted validation errors."""

    model_config = ConfigDict(hide_input_in_errors=True)


class Assignment(_Private):
    """One scored opportunity, its sampling unit and an approved reporting group."""

    entity: Identifier = Field(repr=False)
    unit: Identifier = Field(repr=False)
    segment: Identifier


class Roster(_Private):
    """Bind every scored opportunity to its unit and group before looking at labels."""

    selection_digest: Digest
    members: tuple[Assignment, ...] = Field(repr=False, min_length=1)


class AuditPlan(_Private):
    """Declare the decision windows in order and all expected groups, even absent ones."""

    windows: tuple[Roster, ...] = Field(min_length=1)
    outcome_definition: Identifier
    segments: tuple[Identifier, ...] = Field(min_length=1)
    minimum_units: PositiveInt
    ranking: Literal["descending-score-ascending-id-v1"] = "descending-score-ascending-id-v1"


class Snapshot(_Private):
    """One source revision with explicit coverage and any available outcome records."""

    selection_digest: Digest
    source_digest: Digest
    source_complete: bool
    outcomes: tuple[Outcome, ...] = Field(repr=False)


class Counts(Contract):
    """Unknown slots are open, missing or late. Hits are observed losses."""

    total: int
    hits: int
    negatives: int
    unknown: int
    open_window: int
    missing: int
    late: int


class ListAudit(Contract):
    """A boundary size above one means equal scores at the last slot."""

    counts: Counts
    units: int
    boundary_size: int
    boundary_selected: int
    metrics: Metrics | None


class SegmentSupport(Contract):
    """Support within the original population, without reranking the segment."""

    segment: Identifier
    counts: Counts
    units: int
    reference_slots: int
    candidate_slots: int
    blockers: tuple[str, ...]


class WindowAudit(Contract):
    """One decision at its original capacity. Both methods share all outcome checks."""

    selection_digest: Digest
    source_digest: Digest
    outcome_digest: Digest
    cutoff: Time
    window_end: Time
    source_complete: bool
    blockers: tuple[str, ...]
    population: Counts
    units: int
    capacity: PositiveInt
    overlap: int
    reference: ListAudit
    candidate: ListAudit
    segments: tuple[SegmentSupport, ...]


class AuditReport(Contract):
    """Separate decisions with the union of declared units, never a pooled estimate."""

    plan_digest: Digest
    observed_through: Time
    rule_version: Identifier
    candidate_version: Identifier
    outcome_definition: Identifier
    minimum_units: PositiveInt
    units: int
    windows: tuple[WindowAudit, ...]
    authorized: Literal[False] = False
    limitations: Literal["Descriptive only. Unit independence and coverage require review."] = (
        "Descriptive only. Unit independence and coverage require review."
    )


def _selection(workspace: Path, key: str) -> Selection:
    """Read verified historical bytes without exposing a file path or private rows."""
    try:
        return _read(workspace / "business-baselines", key, Selection)
    except (OSError, ValueError, TypeError, OverflowError, RecursionError):
        raise ValueError("cannot verify frozen selection") from None


def _visible(
    selection: Selection, source: Snapshot, through: datetime
) -> tuple[dict[str, str], str]:
    """Match complete identities before counting. Conceal unavailable loss flags."""
    states = {
        r.entity: "open" if through < selection.window_end else "missing"
        for r in selection.rankings
    }
    distinct(tuple(row.entity for row in source.outcomes), "outcomes per selection")
    evidence: dict[str, str] = {}
    for row in source.outcomes:
        if (
            row.entity not in states
            or row.cutoff != selection.cutoff
            or row.window_end != selection.window_end
            or row.mature_at < selection.window_end
        ):
            raise ValueError("outcome identity or maturity differs from selection")
        if through >= row.mature_at:
            states[row.entity] = "hit" if row.lost else "negative"
            evidence[row.entity] = row.digest()
        elif through >= selection.window_end:
            states[row.entity] = "late"
    return states, canonical_digest({"states": {**states}, "available": {**evidence}})


def _counts(ids: frozenset[str], states: dict[str, str]) -> Counts:
    """Reconcile the original denominator, including unavailable outcomes."""
    n = Counter(states[key] for key in ids)
    return Counts(
        total=len(ids),
        hits=n["hit"],
        negatives=n["negative"],
        unknown=n["open"] + n["missing"] + n["late"],
        open_window=n["open"],
        missing=n["missing"],
        late=n["late"],
    )


def _window(
    plan: AuditPlan, roster: Roster, selection: Selection, source: Snapshot, through: datetime
) -> WindowAudit:
    """Reconstruct both lists once, then review the same outcomes for each."""
    reference = _rank(selection, "reference")
    candidate = _rank(selection, "candidate")
    units = {m.entity: m.unit for m in roster.members}
    groups: dict[str, set[str]] = defaultdict(set)
    for member in roster.members:
        groups[member.segment].add(member.entity)
    states, digest = _visible(selection, source, through)
    population = _counts(frozenset(units), states)

    def blockers(counts: Counts) -> list[str]:
        """Withhold comparison even when incomplete rows fall below both boundaries."""
        reasons = []
        if not source.source_complete:
            reasons.append("source_incomplete")
        if counts.unknown:
            reasons.append("unknown_outcomes")
        return reasons

    withheld = blockers(population)

    def describe(ranked: _List) -> ListAudit:
        """Apply the shared legacy rates only to complete windows."""
        counts = _counts(ranked.selected, states)
        return ListAudit(
            counts=counts,
            units=len({units[k] for k in ranked.selected}),
            boundary_size=ranked.boundary_size,
            boundary_selected=ranked.boundary_selected,
            metrics=None
            if withheld
            else _metrics(counts.hits, selection.capacity, population.hits),
        )

    def support(segment: str) -> SegmentSupport:
        """Report every predeclared segment, including unsupported groups."""
        ids = frozenset(groups[segment])
        counts = _counts(ids, states)
        size = len({units[k] for k in ids})
        reasons = blockers(counts)
        if not ids:
            reasons.append("absent")
        elif size < plan.minimum_units:
            reasons.append("few_units")
        return SegmentSupport(
            segment=segment,
            counts=counts,
            units=size,
            reference_slots=len(ids & reference.selected),
            candidate_slots=len(ids & candidate.selected),
            blockers=tuple(reasons),
        )

    return WindowAudit(
        selection_digest=roster.selection_digest,
        source_digest=source.source_digest,
        outcome_digest=digest,
        cutoff=selection.cutoff,
        window_end=selection.window_end,
        source_complete=source.source_complete,
        blockers=tuple(withheld),
        population=population,
        units=len(set(units.values())),
        capacity=selection.capacity,
        overlap=len(reference.selected & candidate.selected),
        reference=describe(reference),
        candidate=describe(candidate),
        segments=tuple(support(segment) for segment in plan.segments),
    )


def audit(
    workspace: Path,
    plan: AuditPlan,
    expected_digest: str,
    snapshots: tuple[Snapshot, ...],
    *,
    observed_through: Time,
) -> AuditReport:
    """Replay original decisions against one dated snapshot for each selection.

    Retain the plan digest independently before labels. Use a private workspace.
    Invalid bindings or unreadable evidence stop the entire audit. Missing labels
    leave slots unknown. This operation writes nothing and authorizes no action.
    """
    try:
        plan = AuditPlan.model_validate(plan)
        through = TypeAdapter(Time).validate_python(observed_through, strict=True)
        sources = TypeAdapter(tuple[Snapshot, ...]).validate_python(snapshots, strict=True)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("invalid audit plan, review time or snapshot") from None
    if plan.digest() != expected_digest:
        raise ValueError("audit plan differs from frozen digest")
    distinct(plan.segments, "declared segments")
    segments = set(plan.segments)
    keys = tuple(r.selection_digest for r in plan.windows)
    distinct(keys, "window selections")
    by_key = {s.selection_digest: s for s in sources}
    if len(by_key) != len(sources) or set(keys) != by_key.keys():
        raise ValueError("supply one source snapshot per selection")
    decisions = tuple(_selection(workspace, key) for key in keys)
    first = decisions[0]
    previous = None
    units: dict[str, str] = {}
    for roster, decision in zip(plan.windows, decisions, strict=True):
        if decision.cutoff > through or (previous is not None and decision.cutoff <= previous):
            raise ValueError("supply past cutoffs in strictly increasing order")
        previous = decision.cutoff
        if (
            decision.rule_version != first.rule_version
            or decision.candidate_version != first.candidate_version
            or decision.window_end - decision.cutoff != first.window_end - first.cutoff
        ):
            raise ValueError("use common ranking versions and outcome horizon")
        ids = tuple(m.entity for m in roster.members)
        distinct(ids, "roster members")
        if set(ids) != {row.entity for row in decision.rankings}:
            raise ValueError("roster differs from selection")
        for member in roster.members:
            if (
                member.segment not in segments
                or units.setdefault(member.entity, member.unit) != member.unit
            ):
                raise ValueError("undeclared segment or inconsistent unit")
    return AuditReport(
        plan_digest=expected_digest,
        observed_through=through,
        rule_version=first.rule_version,
        candidate_version=first.candidate_version,
        outcome_definition=plan.outcome_definition,
        minimum_units=plan.minimum_units,
        units=len(set(units.values())),
        windows=tuple(
            _window(plan, r, d, by_key[r.selection_digest], through)
            for r, d in zip(plan.windows, decisions, strict=True)
        ),
    )
