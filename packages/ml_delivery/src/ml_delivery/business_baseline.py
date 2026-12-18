"""Offline comparison of two frozen rankings under a common capacity constraint."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Self

from ml_contracts.base import Contract, Digest, Identifier, PositiveInt, canonical_digest, distinct
from pydantic import AwareDatetime, TypeAdapter, model_validator

from .assessment import _read, _save


class Ranking(Contract):
    """Both scores must be available by the decision cutoff. Larger means higher risk."""

    entity: Identifier
    available_at: AwareDatetime
    reference: float
    candidate: float


class Selection(Contract):
    """One fixed population, decision time and observation window for both methods."""

    rule_version: Identifier
    candidate_version: Identifier
    cutoff: AwareDatetime
    window_end: AwareDatetime
    capacity: PositiveInt
    rankings: tuple[Ranking, ...]

    @model_validator(mode="after")
    def check(self) -> Self:
        """Require enough distinct, timely score pairs to fill both lists."""
        distinct(tuple(row.entity for row in self.rankings), "entities")
        cutoff = self.cutoff.astimezone(UTC)
        if self.window_end.astimezone(UTC) <= cutoff or self.capacity > len(self.rankings):
            raise ValueError("check the outcome window and capacity")
        if any(row.available_at.astimezone(UTC) > cutoff for row in self.rankings):
            raise ValueError("scores must be available by the cutoff")
        return self


class Outcome(Contract):
    """A finalized loss indicator for one entity over the specified window."""

    entity: Identifier
    cutoff: AwareDatetime
    window_end: AwareDatetime
    mature_at: AwareDatetime
    lost: bool


class Metrics(Contract):
    """Losses identified, divided by capacity and by all losses respectively."""

    hits: int
    precision: float
    loss_share_found: float | None


class Comparison(Contract):
    """Aggregate descriptive evidence has no authority to trigger an action."""

    selection_digest: Digest
    outcome_digest: Digest
    observed_through: AwareDatetime
    entities: PositiveInt
    capacity: PositiveInt
    losses: int
    reference: Metrics
    candidate: Metrics
    exclusions: Literal[0] = 0
    authorized: Literal[False] = False
    limitations: Literal["Historical ranking only. No causal or statistical claim."] = (
        "Historical ranking only. No causal or statistical claim."
    )


def freeze_selection(workspace: Path, selection: Selection) -> str:
    """Publish a create-only plan. Preserve the returned digest independently before labels."""
    checked = Selection.model_validate(selection)
    digest = checked.digest()
    root = workspace / "business-baselines"
    try:
        _save(root / digest, checked.model_dump_json())
    except FileExistsError:
        _read(root, digest, Selection)
    return digest


def review(
    workspace: Path,
    selection_digest: str,
    outcomes: tuple[Outcome, ...],
    *,
    observed_through: datetime,
) -> Comparison:
    """Reconstruct both lists before evaluating exactly one mature outcome per entity."""
    plan = _read(workspace / "business-baselines", selection_digest, Selection)

    def select(method: Literal["reference", "candidate"]) -> set[str]:
        """Break ties by identifier independently of the outcomes or input order."""
        ranked = sorted(plan.rankings, key=lambda r: (-getattr(r, method), r.entity))
        return {row.entity for row in ranked[: plan.capacity]}

    reference, candidate = select("reference"), select("candidate")
    through = TypeAdapter(AwareDatetime).validate_python(observed_through, strict=True)
    through = through.astimezone(UTC)
    labels = {row.entity: row for row in map(Outcome.model_validate, outcomes)}
    if len(labels) != len(outcomes) or labels.keys() != {r.entity for r in plan.rankings}:
        raise ValueError("supply exactly one outcome per frozen entity")
    end = plan.window_end.astimezone(UTC)
    for label in labels.values():
        if (
            label.cutoff.astimezone(UTC) != plan.cutoff.astimezone(UTC)
            or label.window_end.astimezone(UTC) != end
            or not end <= label.mature_at.astimezone(UTC) <= through
        ):
            raise ValueError("outcome window differs or labels are immature")
    losses = {entity for entity, label in labels.items() if label.lost}

    def metrics(selected: set[str]) -> Metrics:
        """Keep loss share undefined if no losses occurred."""
        hits = len(selected & losses)
        return Metrics(
            hits=hits,
            precision=hits / plan.capacity,
            loss_share_found=hits / len(losses) if losses else None,
        )

    return Comparison(
        selection_digest=selection_digest,
        outcome_digest=canonical_digest({k: v.digest() for k, v in labels.items()}),
        observed_through=through,
        entities=len(labels),
        capacity=plan.capacity,
        losses=len(losses),
        reference=metrics(reference),
        candidate=metrics(candidate),
    )
