"""Versioned, local-only delivery records. None grants operational authority."""

from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, Field, field_validator, model_validator

from .base import (
    Contract,
    Digest,
    Identifier,
    NonEmpty,
    PositiveInt,
    SafeValueError,
    canonical_digest,
)


class Score(Contract):
    """One observed key and time. Null is distinct from zero. No binary floats."""

    key: NonEmpty
    as_of: AwareDatetime
    value: Annotated[str, Field(pattern=r"^-?[0-9]{1,64}(\.[0-9]{1,64})?$")] | None
    unit: NonEmpty

    @field_validator("as_of")
    @classmethod
    def utc(cls, value: datetime) -> datetime:
        """Equivalent instants compare equal regardless of their source offset."""
        return value.astimezone(UTC)

    @field_validator("value")
    @classmethod
    def canonical_decimal(cls, value: str | None) -> str | None:
        """Strip redundant digits without rounding through the decimal context."""
        if value is None:
            return None
        amount = Decimal(value)
        if not amount:
            return "0"
        fixed = format(amount, "f")
        return fixed.rstrip("0").rstrip(".") if "." in fixed else fixed

    def identity(self) -> str:
        """Retain leading zeros and scope repeated keys by observation time."""
        return canonical_digest([self.key, self.as_of.isoformat()])


def batch_digest(rows: tuple[Score, ...]) -> str:
    """Bind exactly one value and unit to every key and timestamp."""
    if not rows:
        raise ValueError("Cannot stage an empty batch")
    values = {row.identity(): row.digest() for row in rows}
    if len(values) != len(rows):
        raise ValueError("Found duplicate score keys")
    return canonical_digest(dict(values))


class Evidence(Contract):
    """Applications reconstruct these facts from trusted records on every check.

    The source manifest binds code and package revisions, runtime binds installed
    artifacts, policy binds the feature and split specifications, and lineage
    binds both snapshots with their governed source, cutoffs and maturity.
    """

    tenant: Identifier
    target: Identifier
    run_id: Identifier
    owner: Identifier
    purpose: Identifier
    source_digest: Digest
    runtime_digest: Digest
    model_digest: Digest
    policy_digest: Digest
    reference_digest: Digest
    assessment_digest: Digest
    lineage_digest: Digest
    training_snapshot: Digest
    scoring_snapshot: Digest
    rows_digest: Digest
    eligible: bool
    valid_until: AwareDatetime


class Receipt(Contract):
    """Readback of a committed destination attempt."""

    evidence_digest: Digest
    attempt_id: Identifier
    rows_digest: Digest
    count: PositiveInt
    distinct_keys: PositiveInt


class Candidate(Contract):
    """Two independent write attempts produced identical persisted results."""

    evidence: Evidence
    receipts: tuple[Receipt, Receipt]
    simulated: Literal[True] = True

    @model_validator(mode="after")
    def match(self) -> Self:
        """Disallow mixed runs, duplicate attempts and inconsistent counts."""
        first, second = self.receipts
        if first.attempt_id == second.attempt_id or any(
            r.rows_digest != self.evidence.rows_digest
            or r.evidence_digest != self.evidence.digest()
            or r.count != first.count
            or r.count != r.distinct_keys
            for r in self.receipts
        ):
            raise SafeValueError("Mismatched destination receipts")
        return self


class Approval(Contract):
    """A simulated review can only apply to this exact candidate and window."""

    candidate: Candidate
    reviewer: Identifier
    issued: AwareDatetime
    expires: AwareDatetime

    @model_validator(mode="after")
    def window(self) -> Self:
        """A reviewer cannot extend the life of the evidence."""
        if not self.issued < self.expires <= self.candidate.evidence.valid_until:
            raise SafeValueError("Invalid approval window")
        return self


class Revocation(Contract):
    """Immutable withdrawal of a particular approval."""

    approval_digest: Digest
    reviewer: Identifier
    revoked_at: AwareDatetime


class Deployment(Contract):
    """Append-only simulated routing decision. Manual means scoring is disabled."""

    generation: PositiveInt
    operator: Identifier
    recorded: AwareDatetime
    state: Literal["deployed", "restored", "manual"]
    approval: Approval | None
    simulated: Literal[True] = True
