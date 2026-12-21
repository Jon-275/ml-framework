"""Private, label-free predictions bound to the original batch and the approved model."""

from typing import Annotated, Literal, Self

from pydantic import Field, TypeAdapter, model_validator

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


class _Receipt(ContractBase):
    """The coordinator must verify provenance against an independent committed receipt."""

    artifact_run: Name
    config_id: Digest
    source_digest: Digest
    model_digest: Digest
    membership: Digest
    counts: dict[str, int]


class ScoredBatch(_Receipt):
    """Private probabilities from a saved classifier."""

    calibrated: bool
    rows: tuple[ScoredRow, ...]

    @model_validator(mode="after")
    def reconcile(self) -> Self:
        """Reject missing, duplicated or changed key bindings."""
        _reconcile(self, self.rows)
        return self


class TabularRow(ContractBase):
    """One private prediction on the original scale or an integer group assignment."""

    key: NonEmpty
    unit: NonEmpty
    value: int | float


class TabularBatch(_Receipt):
    """Numeric estimates and assignments cannot substitute for classifier probabilities."""

    task: Literal["regression", "clustering", "forecasting"]
    rows: tuple[TabularRow, ...]

    @model_validator(mode="after")
    def reconcile(self) -> Self:
        """Require nonnegative integer assignments and intact coverage."""
        _reconcile(self, self.rows)
        if self.task == "clustering" and any(
            type(row.value) is not int or row.value < 0 for row in self.rows
        ):
            raise ValueError("invalid cluster assignment")
        return self


def _reconcile(receipt: _Receipt, rows: tuple[ScoredRow | TabularRow, ...]) -> None:
    distinct(tuple(row.key for row in rows), "score keys")
    if (
        receipt.counts != batch_counts(len(rows))
        or any(not r.key.strip() or not r.unit.strip() for r in rows)
        or receipt.membership != canonical_digest([[r.key, r.unit] for r in rows])
    ):
        raise ValueError("invalid score coverage")


_BATCH = TypeAdapter(ScoredBatch | TabularBatch)


def read_batch(data: bytes | str) -> ScoredBatch | TabularBatch:
    """Validate either private batch representation."""
    return _BATCH.validate_json(data)
