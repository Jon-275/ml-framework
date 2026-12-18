"""Dataset definitions; row-level checks belong to future data adapters.

A dataset's features are described by the one feature-schema contract,
:class:`~ml_contracts.FeatureSchema` (plan §3.2, P2-5). A :class:`DatasetSpec`
either embeds one in ``feature_schema``, and its feature columns must then be
exactly that schema's projection, or derives one from its columns with
:meth:`DatasetSpec.to_feature_schema`. :func:`column_spec_for` and
:func:`feature_spec_for` are the two directions of that projection.
"""

from __future__ import annotations

import enum
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AwareDatetime,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from .base import ColumnName, Contract, Digest, Identifier, NonEmpty, SafeValueError, distinct
from .features import FeatureAvailability, FeatureSchema, FeatureSpec

ColumnDtype = Literal["integer", "float", "string", "boolean", "datetime"]
#: When a column's value is known; ``"after_outcome"`` is a label, never a feature.
ColumnAvailability = FeatureAvailability | Literal["after_outcome"]


class ColumnSpec(Contract):
    """One dataset column: its storage dtype, whether it may be null, and when it is known.

    A feature column is the projection of its :class:`~ml_contracts.FeatureSpec`
    (:func:`column_spec_for`); categories, units and fill values live only in
    the feature schema.
    """

    name: ColumnName
    dtype: ColumnDtype
    nullable: bool = False
    availability: ColumnAvailability = "at_origin"


def column_spec_for(feature: FeatureSpec) -> ColumnSpec:
    """The dataset column that holds ``feature``'s raw values.

    A categorical is stored as a ``string`` column. The column is nullable
    unless the feature rejects missing values, since ``"fill"`` and ``"keep"``
    both accept a missing raw value. The availability is the feature's.
    """
    return ColumnSpec(
        name=feature.name,
        dtype="string" if feature.dtype == "categorical" else feature.dtype,
        nullable=feature.missing != "reject",
        availability=feature.availability,
    )


def feature_spec_for(column: ColumnSpec) -> FeatureSpec:
    """The feature a bare dataset column describes, with nothing the column lacks.

    A column has no categories, unit or fill value, so the feature has none:
    a ``string`` column is a ``string`` feature, and a nullable column keeps
    missing values (``missing="keep"``) where a non-nullable one rejects them.
    ``column_spec_for(feature_spec_for(column)) == column`` for every column a
    feature may have.

    Raises:
        SafeValueError: the column is known only after the outcome.
    """
    if column.availability == "after_outcome":
        raise SafeValueError(f"{column.name}: a column known only after the outcome is no feature")
    return FeatureSpec(
        name=column.name,
        dtype=column.dtype,
        missing="keep" if column.nullable else "reject",
        availability=column.availability,
    )


class _Default(enum.Enum):
    """Marks an argument left at its default, where ``None`` is a meaningful value."""

    EVENT_TIME = "event_time"


class SplitSpec(Contract):
    strategy: Literal["random", "temporal", "entity", "ordered"]
    validation_fraction: Annotated[float, Field(gt=0, lt=1)] = 0.2
    test_fraction: Annotated[float, Field(gt=0, lt=1)] = 0.2
    seed: int = 42
    #: Temporal splits only: how many time periods past its snapshot a row's
    #: label looks (e.g. 3 for "churns within 3 months"). Rows whose label window
    #: reaches the next partition are purged. 0 and 1 drop nothing.
    label_horizon: Annotated[int, Field(ge=0)] = 0

    @model_validator(mode="after")
    def training_remains(self) -> Self:
        if self.validation_fraction + self.test_fraction >= 1:
            raise ValueError("validation and test fractions must leave training rows")
        if self.label_horizon > 1 and self.strategy != "temporal":
            raise ValueError("label_horizon purging needs a temporal split")
        return self

    @model_serializer(mode="wrap")
    def _omit_default_label_horizon(self, handler: SerializerFunctionWrapHandler) -> Any:
        """Leave ``label_horizon`` out of dumps (and so digests) while it is 0.

        ``label_horizon`` was added after contracts, snapshots and releases had
        already been bound to digests. Omitting the default keeps every
        unpurged spec byte-identical to before, so stored ``dataset_digest``
        values still match; a non-zero horizon is included and changes the
        digest, as it changes the split.
        """
        data = handler(self)
        if self.label_horizon == 0 and isinstance(data, dict):
            data.pop("label_horizon", None)
        return data


class DatasetSpec(Contract):
    """A dataset: its columns, which of them are features, the target, keys and split.

    ``feature_schema``, when set, is the source of truth for the features:
    ``features`` must list its feature names in order, and each feature column
    must equal its :func:`column_spec_for` projection. Without it the schema
    is derived from the columns (:meth:`to_feature_schema`). It is left out of
    dumps while unset, so a dataset written before it existed keeps its digest.
    """

    kind: Literal["dataset"] = "dataset"
    dataset_id: Identifier
    columns: Annotated[tuple[ColumnSpec, ...], Field(min_length=1)]
    features: Annotated[tuple[ColumnName, ...], Field(min_length=1)]
    target: ColumnName | None = None
    primary_key: Annotated[tuple[ColumnName, ...], Field(min_length=1)]
    entity_columns: tuple[ColumnName, ...] = ()
    time_column: ColumnName | None = None
    split: SplitSpec
    feature_schema: FeatureSchema | None = None

    @model_serializer(mode="wrap")
    def _omit_unset_feature_schema(self, handler: SerializerFunctionWrapHandler) -> Any:
        """Leave ``feature_schema`` out of dumps (and so digests) while it is unset.

        Contracts, snapshots and releases were bound to dataset digests before
        the field existed; omitting ``None`` keeps them byte-identical.
        """
        data = handler(self)
        if self.feature_schema is None and isinstance(data, dict):
            data.pop("feature_schema", None)
        return data

    @model_validator(mode="after")
    def coherent_columns(self) -> Self:
        """Columns are declared once, references resolve and the split has what it needs."""
        names = tuple(column.name for column in self.columns)
        distinct(names, "column names")
        distinct(self.features, "features")
        distinct(self.primary_key, "primary key")
        distinct(self.entity_columns, "entity columns")
        references = set(self.features + self.primary_key + self.entity_columns)
        references.update(item for item in (self.target, self.time_column) if item is not None)
        if missing := references - set(names):
            raise ValueError(f"undeclared columns: {sorted(missing)}")
        if self.target in self.features:
            raise ValueError("target cannot be an input feature")
        columns = {column.name: column for column in self.columns}
        if any(columns[name].availability == "after_outcome" for name in self.features):
            raise ValueError("features cannot be available only after the outcome")
        if self.time_column is not None and columns[self.time_column].dtype != "datetime":
            raise ValueError("time column must have datetime dtype")
        if self.split.strategy == "temporal" and self.time_column is None:
            raise ValueError("temporal split requires a time column")
        if self.split.strategy == "ordered" and (
            len(self.primary_key) != 1 or columns[self.primary_key[0]].dtype != "integer"
        ):
            raise ValueError("ordered split requires one integer sequence primary key")
        if self.split.strategy == "entity" and not self.entity_columns:
            raise ValueError("entity split requires entity columns")
        if any(columns[name].nullable for name in self.primary_key):
            raise ValueError("primary key columns cannot be nullable")
        if self.feature_schema is not None:
            self._check_feature_schema(self.feature_schema)
        return self

    def _check_feature_schema(self, schema: FeatureSchema) -> None:
        """Refuse a feature schema this dataset's columns do not carry exactly.

        Raises:
            SafeValueError: the features differ, a feature column is not the
                schema's projection, the entity key is not a non-nullable id
                column, or a declared event-time column is not a datetime.
        """
        if tuple(spec.name for spec in schema.features) != self.features:
            raise SafeValueError("features must be the feature schema's features, in order")
        columns = {column.name: column for column in self.columns}
        for spec in schema.features:
            expected = column_spec_for(spec)
            if columns[spec.name] != expected:
                raise SafeValueError(
                    f"{spec.name}: the column must be the feature schema's projection "
                    f"(dtype={expected.dtype}, nullable={expected.nullable}, "
                    f"availability={expected.availability})"
                )
        entity = columns.get(schema.entity_key)
        if entity is None or entity.nullable or entity.dtype not in ("string", "integer"):
            raise SafeValueError(
                f"entity_key {schema.entity_key} must be a non-nullable string or integer column"
            )
        event = columns.get(schema.event_time)
        if event is not None and event.dtype != "datetime":
            raise SafeValueError(f"event_time {schema.event_time} must be a datetime column")

    @classmethod
    def from_feature_schema(
        cls,
        schema: FeatureSchema,
        *,
        dataset_id: str,
        split: SplitSpec,
        columns: tuple[ColumnSpec, ...] = (),
        target: str | None = None,
        primary_key: tuple[str, ...] | None = None,
        entity_columns: tuple[str, ...] | None = None,
        time_column: str | None | _Default = _Default.EVENT_TIME,
    ) -> Self:
        """A dataset whose features are ``schema``'s, with ``schema`` embedded.

        ``columns`` declares the columns that are not features (the target,
        extra keys). The entity key (as ``string``) and the event time (as
        ``datetime``) follow if ``columns`` does not declare them, then the
        feature columns, the schema's projections in schema order. By default
        the primary key is ``(entity_key, event_time)``, the entity columns
        are ``(entity_key,)`` and the time column is the event time. Pass
        ``time_column=None`` for a dataset with no time column: the event
        time is then not declared (unless ``columns`` declares it) and the
        default primary key is ``(entity_key,)``. Any other time column is
        refused: the event time is the row's time in serving, so a dataset
        built from the schema splits on that same column. A dataset with a
        different time column is built directly and the schema attached
        with :meth:`with_feature_schema`.

        Raises:
            SafeValueError: ``columns`` redeclares a feature, or
                ``time_column`` is neither ``None`` nor the event time.
            pydantic.ValidationError: the resulting dataset is incoherent.
        """
        names = tuple(spec.name for spec in schema.features)
        if clash := {column.name for column in columns} & set(names):
            raise SafeValueError(f"columns cannot redeclare schema features: {sorted(clash)}")
        # Resolve the time column first: without one, the rows carry no event
        # time (serving supplies it with ``validate_rows(as_of=...)``), so it
        # is neither declared nor part of the default key.
        resolved_time = schema.event_time if isinstance(time_column, _Default) else time_column
        if resolved_time is not None and resolved_time != schema.event_time:
            raise SafeValueError(
                "time_column must be the schema's event_time or None; build a dataset "
                "with another time column directly and attach the schema with "
                "with_feature_schema"
            )
        declared = {column.name for column in columns}
        keys: list[ColumnSpec] = []
        if schema.entity_key not in declared:
            keys.append(ColumnSpec(name=schema.entity_key, dtype="string"))
        if resolved_time is not None and schema.event_time not in declared:
            keys.append(ColumnSpec(name=schema.event_time, dtype="datetime"))
        default_key = (
            (schema.entity_key,)
            if resolved_time is None
            else (schema.entity_key, schema.event_time)
        )
        return cls(
            dataset_id=dataset_id,
            columns=(*columns, *keys, *(column_spec_for(spec) for spec in schema.features)),
            features=names,
            target=target,
            primary_key=default_key if primary_key is None else primary_key,
            entity_columns=(schema.entity_key,) if entity_columns is None else entity_columns,
            time_column=resolved_time,
            split=split,
            feature_schema=schema,
        )

    def _replace_schema(self, schema: FeatureSchema | None) -> Self:
        """This dataset, revalidated, with ``feature_schema`` set to ``schema``."""
        values = {name: getattr(self, name) for name in type(self).model_fields}
        values["feature_schema"] = schema
        return type(self)(**values)

    def with_feature_schema(self, schema: FeatureSchema) -> Self:
        """This dataset with ``schema`` embedded and its columns unchanged.

        Use it to attach categories, units and fill values to an existing
        dataset; the schema must match the columns exactly.

        Raises:
            pydantic.ValidationError: the schema does not match the columns.
        """
        return self._replace_schema(schema)

    def without_feature_schema(self) -> Self:
        """This dataset with no embedded schema, the form written before P2-5."""
        return self._replace_schema(None)

    def feature_specs(self) -> tuple[FeatureSpec, ...]:
        """Every feature's :class:`~ml_contracts.FeatureSpec`, in ``features`` order.

        The embedded schema's specs, or :func:`feature_spec_for` of each
        feature column. Training code reads feature types here, so it sees
        the same specs serving validates with.
        """
        if self.feature_schema is not None:
            return self.feature_schema.features
        columns = {column.name: column for column in self.columns}
        return tuple(feature_spec_for(columns[name]) for name in self.features)

    def to_feature_schema(
        self,
        *,
        schema_id: str | None = None,
        entity_key: str | None = None,
        event_time: str | None = None,
        extra_columns: Literal["reject", "ignore"] | None = None,
    ) -> FeatureSchema:
        """This dataset's feature schema: the embedded one, or one derived from the columns.

        Embedded: it is returned as is, and an argument that disagrees with it
        is an error. Derived: the features are :meth:`feature_specs`;
        ``schema_id`` defaults to ``dataset_id``; ``entity_key`` to the single
        entity column, else the single primary-key column other than the time
        column; ``event_time`` to the time column; and ``extra_columns`` to
        ``"reject"``. An event time the dataset does not declare is allowed,
        for rows that get it from ``validate_rows(as_of=...)``.

        Raises:
            SafeValueError: an argument disagrees with the embedded schema, the
                entity key or event time cannot be inferred, or the derived
                schema does not fit the columns.
        """
        embedded = self.feature_schema
        if embedded is not None:
            requested = {
                "schema_id": schema_id,
                "entity_key": entity_key,
                "event_time": event_time,
                "extra_columns": extra_columns,
            }
            for name, value in requested.items():
                if value is not None and value != getattr(embedded, name):
                    raise SafeValueError(f"{name} differs from the embedded feature schema")
            return embedded
        if entity_key is None:
            candidates = self.entity_columns or tuple(
                name for name in self.primary_key if name != self.time_column
            )
            if len(candidates) != 1:
                raise SafeValueError("pass entity_key: the dataset has no single entity column")
            entity_key = candidates[0]
        if event_time is None:
            if self.time_column is None:
                raise SafeValueError("pass event_time: the dataset has no time column")
            event_time = self.time_column
        schema = FeatureSchema(
            schema_id=self.dataset_id if schema_id is None else schema_id,
            features=self.feature_specs(),
            entity_key=entity_key,
            event_time=event_time,
            extra_columns="reject" if extra_columns is None else extra_columns,
        )
        self._check_feature_schema(schema)
        return schema


class DataSnapshotRef(Contract):
    kind: Literal["snapshot"] = "snapshot"
    snapshot_id: Identifier
    dataset_digest: Digest
    content_sha256: Digest
    artifact_ref: NonEmpty
    source_version: NonEmpty
    preparation_revision: NonEmpty
    as_of: AwareDatetime
    extracted_at: AwareDatetime
    row_count: Annotated[int, Field(ge=0)]

    @model_validator(mode="after")
    def ordered_times(self) -> Self:
        if self.as_of > self.extracted_at:
            raise ValueError("snapshot as_of cannot follow extraction")
        return self
