"""Private, label-free predictions bound to the original batch and the approved model."""

from typing import Annotated, Self

from pydantic import Field, model_validator

from .base import ContractBase, Digest, NonEmpty, canonical_digest, distinct
from .workflow import Name


def batch_counts(size: int) -> dict[str, int]:
    """A score-only run has no fit, holdout or outcomes."""
    if size <= 0:
        raise ValueError("empty batch")
    return {"train": 0, "validation": 0, "audit": 0, "purged": 0, "score": size}


class ScoredRow(ContractBase):
    """One private positive-class probability per supplied observation."""

    key: NonEmpty
    unit: NonEmpty
    probability: Annotated[float, Field(ge=0, le=1)]


class ScoredBatch(ContractBase):
    """The coordinator must verify provenance against an independent committed receipt."""

    artifact_run: Name
    config_id: Digest
    source_digest: Digest
    model_digest: Digest
    membership: Digest
    calibrated: bool
    counts: dict[str, int]
    rows: tuple[ScoredRow, ...]

    @model_validator(mode="after")
    def reconcile(self) -> Self:
        """Reject missing, duplicated or changed key bindings."""
        distinct(tuple(row.key for row in self.rows), "score keys")
        if (
            self.counts != batch_counts(len(self.rows))
            or any(not r.key.strip() or not r.unit.strip() for r in self.rows)
            or self.membership != canonical_digest([[r.key, r.unit] for r in self.rows])
        ):
            raise ValueError("invalid score coverage")
        return self
