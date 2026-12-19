"""Versioned selection rules for reconstructing historical feature values."""

from typing import Annotated, Literal, Self

from pydantic import ConfigDict, Field, ValidationInfo, model_validator

from .base import ColumnName, Contract, SafeValueError, distinct

KeyTypes = Annotated[tuple[Literal["integer", "string"], ...], Field(min_length=1)]
MissingRule = Literal["keep", "reject"]


class HistoryRecipe(Contract):
    """Freeze the source, ordered keys and features, both clocks and missing rules.

    The v1 method admits a version only when its effective time and known time
    are both at or before the UTC cutoff. The latest effective time wins, then
    the latest known time. A selected null is distinct from no eligible fact.
    """

    model_config = ConfigDict(hide_input_in_errors=True)
    kind: Literal["history-recipe"] = "history-recipe"
    method: Literal["point-in-time-v1"] = "point-in-time-v1"
    source_revision: Annotated[str, Field(pattern=r"\S", max_length=2048)]
    observation_key: KeyTypes
    entity_key: KeyTypes
    features: Annotated[tuple[ColumnName, ...], Field(min_length=1)]
    absent: MissingRule
    null: MissingRule

    @model_validator(mode="before")
    @classmethod
    def check_fields(cls, data: object, info: ValidationInfo) -> object:
        """Reject extra fields before their names can enter CLI error locations."""
        if isinstance(data, dict) and data.keys() - cls.model_fields.keys():
            raise SafeValueError("unrecognized history recipe field")
        # The before validator exposes JSON arrays as Python lists. Restore
        # tuple inputs only for JSON. Python callers still need strict tuples.
        if info.mode == "json" and isinstance(data, dict):
            return {k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}
        return data

    @model_validator(mode="after")
    def unique_features(self) -> Self:
        """Require a single slot for each feature name."""
        distinct(self.features, "features")
        return self
