"""Source controls and versioned snapshot evidence, independent of storage."""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal, Self

from pydantic import ConfigDict, Field, TypeAdapter, field_validator, model_validator

from .base import (
    Contract,
    ContractBase,
    Digest,
    FrozenTextMap,
    Identifier,
    NonEmpty,
    PositiveInt,
    distinct,
)
from .data import DatasetSpec, DataSnapshotRef
from .intake import ControlTotal
from .timestamps import EvidenceTime

_TIME = TypeAdapter(EvidenceTime)


class SourceDeclaration(Contract):
    """Producer statement supplied separately from the consumer's expectations."""

    source_version: NonEmpty
    preparation_revision: Identifier
    units: FrozenTextMap
    close_revision: Identifier | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def meaningful(self) -> Self:
        """Reject blank revision and unit labels."""
        if not self.source_version.strip() or any(not unit.strip() for unit in self.units.values()):
            raise ValueError("missing source version or unit")
        return self


class Expectations(Contract):
    """Owner-approved controls, optionally including a retained logical table digest."""

    dataset: DatasetSpec
    declaration: SourceDeclaration
    expected_rows: PositiveInt
    controls: Annotated[tuple[ControlTotal, ...], Field(min_length=1)]
    logical_digest: Digest | None = None

    @model_validator(mode="after")
    def coherent(self) -> Self:
        """Check complete physical units and unique numeric controls."""
        columns = {c.name: c.dtype for c in self.dataset.columns}
        units = self.declaration.units
        if units.keys() != columns.keys():
            raise ValueError("declare a unit for each column")
        if any(dtype == "datetime" and units[k] != "UTC" for k, dtype in columns.items()):
            raise ValueError("use UTC for timestamps")
        for feature in self.dataset.feature_specs():
            if feature.unit is not None and units[feature.name] != feature.unit:
                raise ValueError("unit differs from feature schema")
        distinct(tuple(c.column for c in self.controls), "controls")
        for control in self.controls:
            if columns.get(control.column) not in ("integer", "float"):
                raise ValueError("control requires a numeric column")
            if len(control.expected) > 1024:
                raise ValueError("control total is too long")
        return self

    @property
    def batch_revision(self) -> str:
        """Bind all inputs to reconciliation using the original reference format."""
        return f"batch-v1:{self.digest()}"


class SnapshotManifest(ContractBase):
    """Bind a saved table to its specification and, when supplied, checked controls."""

    CURRENT_SCHEMA_VERSION: ClassVar[str] = "0.2.0"
    schema_version: Literal["0.1.0", "0.2.0"] = "0.1.0"
    kind: Literal["snapshot-manifest"] = "snapshot-manifest"
    spec: DatasetSpec
    reference: DataSnapshotRef
    logical_digest: Digest
    expectations: Expectations | None = Field(default=None, exclude_if=lambda value: value is None)

    model_config = ConfigDict(
        json_schema_extra={
            "if": {
                "required": ["schema_version"],
                "properties": {"schema_version": {"const": "0.2.0"}},
            },
            "then": {
                "required": ["expectations"],
                "properties": {
                    "expectations": {
                        "type": "object",
                        "properties": {
                            "declaration": {
                                "required": ["close_revision"],
                                "properties": {"close_revision": {"type": "string"}},
                            }
                        },
                    }
                },
            },
            "else": {"not": {"required": ["expectations"]}},
        }
    )

    @field_validator("reference", mode="before")
    @classmethod
    def precise_instants(cls, value: object) -> object:
        """Check original values before parsing can truncate a fractional second."""
        if isinstance(value, DataSnapshotRef):
            _TIME.validate_python(value.as_of, strict=True)
            _TIME.validate_python(value.extracted_at, strict=True)
        elif isinstance(value, dict):
            parsed = value.copy()
            for field in ("as_of", "extracted_at"):
                parsed[field] = _TIME.validate_python(value.get(field), strict=True)
            return parsed
        return value

    @property
    def unknown_fields(self) -> tuple[str, ...]:
        """Name missing producer and control evidence without changing old bytes."""
        if self.expectations is None:
            return ("preparation_revision", "units", "controls", "close_revision")
        return ()

    @model_validator(mode="after")
    def bound(self) -> Self:
        """Check internal bindings. The snapshot store verifies the actual bytes and rows."""
        ref = self.reference
        if ref.dataset_digest != self.spec.digest() or ref.artifact_ref != "data.parquet":
            raise ValueError("snapshot specification or artifact mismatch")
        expected = self.expectations
        if self.schema_version == "0.1.0":
            if "expectations" in self.model_fields_set:
                raise ValueError("unexpected controls on legacy snapshot")
            return self
        if expected is None or expected.declaration.close_revision is None:
            raise ValueError("missing snapshot controls or close revision")
        if (
            expected.dataset.digest() != ref.dataset_digest
            or expected.declaration.source_version != ref.source_version
            or expected.expected_rows != ref.row_count
            or expected.batch_revision != ref.preparation_revision
            or (
                expected.logical_digest is not None
                and expected.logical_digest != self.logical_digest
            )
        ):
            raise ValueError("snapshot controls do not match the saved reference")
        return self
