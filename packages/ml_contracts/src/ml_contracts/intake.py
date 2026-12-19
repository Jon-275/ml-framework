"""Offline contracts for one decision, a local file and its reviewed outputs."""

from datetime import timedelta
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, Field, model_validator

from .base import ColumnName, Contract, Identifier, NonEmpty, PositiveInt, SafeValueError, distinct
from .data import DatasetSpec


class DecisionSpec(Contract):
    """Purpose and bounds of a decision. Model references are local IDs."""

    kind: Literal["decision-spec"] = "decision-spec"
    decision_id: Identifier
    intended_use: NonEmpty
    prohibited_uses: Annotated[tuple[NonEmpty, ...], Field(min_length=1)]
    users: NonEmpty
    population: NonEmpty
    outcome: NonEmpty
    horizon_days: Annotated[int, Field(gt=0, le=36500)]
    model_ids: Annotated[tuple[Identifier, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def unique_models(self) -> Self:
        """Prevent duplicate work under the same identifier."""
        distinct(self.model_ids, "model ids")
        return self


class OutputSpec(Contract):
    """The local output's row identity and measurement."""

    kind: Literal["output-spec"] = "output-spec"
    primary_key: Annotated[tuple[ColumnName, ...], Field(min_length=1)]
    unit: Identifier
    destination: Identifier
    mode: Literal["create-only"] = "create-only"
    reconciliation: Literal["exact-keys-and-digest"] = "exact-keys-and-digest"

    @model_validator(mode="after")
    def unique_key(self) -> Self:
        """Require a single unambiguous output key."""
        distinct(self.primary_key, "output key")
        return self


class OperationsSpec(Contract):
    """Unassigned owners block operational use but allow offline inspection."""

    kind: Literal["operations-spec"] = "operations-spec"
    model_owner: Identifier | None = None
    data_owner: Identifier | None = None
    business_owner: Identifier | None = None
    operations_owner: Identifier | None = None
    reviewer: Identifier | None = None
    review_interval_days: PositiveInt | None = None
    recovery_minutes: PositiveInt | None = None
    fallback_receipt: Identifier | None = None

    def gaps(self) -> list[str]:
        """List every unresolved requirement without granting authority."""
        missing = [f"missing {k}" for k, v in self.model_dump().items() if v is None]
        if self.reviewer and self.reviewer in {self.model_owner, self.operations_owner}:
            missing.append("assign an independent reviewer")
        return missing


class MappedField(Contract):
    """One CSV source field mapped to one typed dataset column."""

    source: NonEmpty
    column: ColumnName
    unit: NonEmpty
    available_at: NonEmpty | None = None


class ControlTotal(Contract):
    """An exact decimal value supplied independently by the file owner."""

    column: ColumnName
    expected: Annotated[str, Field(pattern=r"^-?[0-9]+(\.[0-9]+)?$")]


class UnitMismatch(SafeValueError):
    """Positions of invalid unit declarations in a structurally valid mapping."""

    def __init__(self, positions: tuple[int, ...]) -> None:
        """Give the operator bounded field references without echoing declared values."""
        self.positions = positions
        noun = "declaration" if len(positions) == 1 else "declarations"
        fields = ", ".join(f"fields[{i}].unit" for i in positions[:10])
        extra = f" and {len(positions) - 10} more" if len(positions) > 10 else ""
        super().__init__(
            f"Check {len(positions)} unit {noun} at {fields}{extra}. "
            "Confirm source units with the owner. Match declared feature units "
            "and use UTC for timestamps. No conversion occurs."
        )


class FieldMapping(Contract):
    """Column lineage, observation cutoff and expected input totals."""

    kind: Literal["field-mapping"] = "field-mapping"
    dataset: DatasetSpec
    source_version: NonEmpty
    preparation_revision: Identifier
    timezone: Literal["UTC"]
    cutoff: AwareDatetime
    horizon_days: Annotated[int, Field(gt=0, le=36500)]
    mature_at: NonEmpty
    fields: tuple[MappedField, ...]
    expected_rows: PositiveInt
    controls: tuple[ControlTotal, ...] = ()

    @model_validator(mode="after")
    def coherent(self) -> Self:
        """Reject ambiguous sources, units and missing point-in-time evidence."""
        spec = self.dataset
        if spec.time_column is None or spec.target is None or not spec.entity_columns:
            raise SafeValueError("declare observation time, entity and outcome")
        columns = {c.name: c for c in spec.columns}
        if columns[spec.time_column].nullable or any(
            columns[c].nullable for c in spec.entity_columns
        ):
            raise SafeValueError("entity and observation time must always be available")
        if self.cutoff.utcoffset() != timedelta(0):
            raise SafeValueError("the cutoff must be in UTC")
        if (
            spec.target in (*spec.primary_key, *spec.entity_columns, spec.time_column)
            or columns[spec.target].nullable
        ):
            raise SafeValueError("the outcome must be present and outside the key")
        distinct(tuple(f.column for f in self.fields), "mapped columns")
        distinct(tuple(f.source for f in self.fields), "source columns")
        if {f.column for f in self.fields} != set(columns):
            raise SafeValueError("map every dataset column exactly once")
        units = {f.name: f.unit for f in spec.feature_specs()}
        invalid_units = []
        for index, f in enumerate(self.fields):
            if bool(f.available_at) != (f.column in spec.features):
                raise SafeValueError("declare availability for every feature only")
            if (
                not f.unit.strip()
                or (columns[f.column].dtype == "datetime" and f.unit != "UTC")
                or (units.get(f.column) and f.unit != units[f.column])
            ):
                invalid_units.append(index)
        if invalid_units:
            raise UnitMismatch(tuple(invalid_units))
        evidence = {f.available_at for f in self.fields if f.available_at}
        if (evidence | {self.mature_at}) & {
            f.source for f in self.fields
        } or self.mature_at in evidence:
            raise SafeValueError("keep timing evidence separate from mapped values")
        distinct(tuple(c.column for c in self.controls), "control totals")
        for c in self.controls:
            if c.column not in columns or columns[c.column].dtype not in ("integer", "float"):
                raise SafeValueError("a control total needs a numeric column")
        return self
