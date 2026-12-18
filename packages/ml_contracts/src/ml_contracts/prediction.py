"""A prediction with its provenance: score, model version, calibration, band and reasons."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from .base import ColumnName, Contract, Digest, NonEmpty, SafeValueError, distinct

__all__ = ["PredictionReason", "PredictionRecord"]

ModelVersion = Annotated[str, Field(pattern=r"^\S{1,128}$")]
Band = Annotated[str, Field(pattern=r"^\S{1,32}$")]


class PredictionReason(Contract):
    """One feature's contribution to a score (for example a SHAP value)."""

    feature: ColumnName
    contribution: float
    detail: Annotated[str, Field(max_length=512)] = ""


class PredictionRecord(Contract):
    """One scored entity.

    ``calibrated`` says whether ``score`` is a probability. Only a calibrated
    score must lie in [0, 1] and only a calibrated score is exposed as
    :attr:`probability`; a rule or ranking score stays a score, so it is never
    reported as a probability by mistake. ``band`` is the model's label for
    the score range (``"A"``, ``"high"``), or None when the model defines no
    bands. ``reasons`` are ordered by absolute contribution, largest first.
    ``feature_schema_digest`` ties the record to the
    :class:`~ml_contracts.features.FeatureSchema` its inputs passed.
    """

    kind: Literal["prediction"] = "prediction"
    entity_id: NonEmpty
    score: float
    model_version: ModelVersion
    calibrated: bool
    band: Band | None = None
    reasons: tuple[PredictionReason, ...] = ()
    feature_schema_digest: Digest | None = None

    @model_validator(mode="after")
    def coherent(self) -> Self:
        """Calibrated scores are probabilities; reasons are unique and ordered."""
        if self.calibrated and not 0.0 <= self.score <= 1.0:
            raise SafeValueError("a calibrated score is a probability and must be in [0, 1]")
        distinct(tuple(reason.feature for reason in self.reasons), "reason features")
        sizes = [abs(reason.contribution) for reason in self.reasons]
        if sizes != sorted(sizes, reverse=True):
            raise SafeValueError("reasons must be ordered by absolute contribution, largest first")
        return self

    @property
    def probability(self) -> float | None:
        """The score as a probability when calibrated, otherwise None."""
        return self.score if self.calibrated else None
