"""One feature schema per model, shared by training and serving.

A :class:`FeatureSchema` declares every feature a model reads: its dtype, the
allowed values of a categorical feature (matched after normalisation), its
unit and what to do when it is missing. :meth:`FeatureSchema.validate_rows`
turns raw rows (CRM records, a serving payload, a training extract) into a
:class:`ValidatedFrame`, or raises :class:`FeatureValidationError` naming every
offending row and field. Training and serving call the same method, so a value
cannot mean one thing in one and something else in the other.

A missing value follows the feature's declared policy, never a constant
written in model code:

* ``"reject"`` (the default): the row is invalid;
* ``"fill"``: replaced by the declared ``fill_value`` (for example a median
  learned at training time and written into the schema);
* ``"keep"``: passed on as ``None`` for a model that handles missing values.

Each feature also says when it is known (``availability``): at the forecast
origin (the default) or, like a calendar hour, in the future too. A value
known only after the outcome is a label, never a feature.

This is the one feature-schema contract (plan §3.2, P2-5). A
:class:`~ml_contracts.DatasetSpec` embeds a ``FeatureSchema`` or derives one
from its columns; ``ColumnSpec`` holds only a feature's projection
(:func:`~ml_contracts.column_spec_for`).
"""

from __future__ import annotations

import math
import numbers
import re
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType
from typing import Annotated, Any, Literal, Self

from pydantic import (
    Field,
    PrivateAttr,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from .base import (
    ColumnName,
    Contract,
    FrozenTextMap,
    Identifier,
    NonEmpty,
    SafeValueError,
    distinct,
)
from .errors import GENERIC_MESSAGE, ErrorEnvelope

__all__ = [
    "FeatureAvailability",
    "FeatureDtype",
    "FeatureIssue",
    "FeatureSchema",
    "FeatureSpec",
    "FeatureValidationError",
    "FeatureValue",
    "MissingPolicy",
    "ValidatedFrame",
    "normalise_category",
]

FeatureDtype = Literal["float", "integer", "boolean", "categorical", "string", "datetime"]
MissingPolicy = Literal["reject", "fill", "keep"]
#: When a feature's value is known: at the forecast origin, or also in the future.
FeatureAvailability = Literal["at_origin", "known_future"]
FeatureValue = float | int | bool | str | datetime | None
FillValue = bool | int | float | str | None

# Every run of characters that are not letters or digits, in any script.
_SEPARATORS = re.compile(r"[\W_]+")
_PREVIEW = 80


def _preview(value: object) -> str:
    """``repr(value)``, shortened so error messages stay bounded."""
    text = repr(value)
    return text if len(text) <= _PREVIEW else text[: _PREVIEW - 3] + "..."


def normalise_category(value: str) -> str:
    """The comparison key of a categorical value.

    Unicode-normalised, case-folded, and every run of characters other than
    letters and digits collapsed to one ``_``: ``"Professional Services"``,
    ``"professional-services"`` and ``" PROFESSIONAL_SERVICES "`` all become
    ``"professional_services"``.
    """
    folded = unicodedata.normalize("NFKC", value).casefold()
    return _SEPARATORS.sub("_", folded).strip("_")


def _is_missing(value: object, dtype: FeatureDtype) -> bool:
    """None, NaN, or a blank string for any dtype other than ``string``.

    NaN is any real number that is not an integer and is NaN: a Python float
    and numpy's ``float16``, ``float32`` and ``float64`` scalars alike (numpy
    registers them as :class:`numbers.Real`). Integers, booleans included,
    are never converted, so a huge id cannot overflow the check.
    """
    if value is None:
        return True
    if (
        isinstance(value, numbers.Real)
        and not isinstance(value, numbers.Integral)
        and math.isnan(value)
    ):
        return True
    return dtype != "string" and isinstance(value, str) and not value.strip()


def _parse_datetime(value: object) -> datetime:
    """``value`` (an ISO 8601 string or a datetime) as a timezone-aware datetime.

    Raises:
        ValueError: not a timestamp, or a naive one.
    """
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.strip())
        except ValueError:
            raise ValueError(f"expected an ISO 8601 timestamp, got {_preview(value)}") from None
    if not isinstance(value, datetime):
        raise SafeValueError(f"expected a timestamp, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise SafeValueError("timestamps must be timezone-aware")
    return value


class FeatureSpec(Contract):
    """One model input: name, dtype, allowed values, unit, missing policy and availability.

    For a ``categorical`` feature, ``allowed_values`` are the declared values
    and ``aliases`` map other spellings to one of them; both are matched after
    :func:`normalise_category`, and the declared spelling is what the model
    sees. A value matching neither is an error, unless ``unknown_value`` names
    a declared catch-all (for example ``"other"``).

    ``availability`` is when the value is known (``"at_origin"`` by default).
    """

    name: ColumnName
    dtype: FeatureDtype
    allowed_values: tuple[NonEmpty, ...] = ()
    #: Read-only (a frozen contract): the cached category lookup can never go stale.
    aliases: FrozenTextMap = Field(default_factory=dict)
    unknown_value: NonEmpty | None = None
    unit: NonEmpty | None = None
    missing: MissingPolicy = "reject"
    fill_value: FillValue = None
    availability: FeatureAvailability = "at_origin"
    #: A cache built on first use; never part of equality, hashing or dumps.
    _lookup: dict[str, str] | None = PrivateAttr(default=None)

    def _identity(self) -> tuple[object, ...]:
        """Every field's value, hashable: what equality and hashing compare.

        The aliases become a frozenset, so their order never matters, as it
        does not for the dict they are declared as.
        """
        return tuple(
            frozenset(self.aliases.items()) if name == "aliases" else getattr(self, name)
            for name in type(self).model_fields
        )

    def __eq__(self, other: object) -> bool:
        """Equal when every field is; the private ``_lookup`` cache is ignored.

        pydantic's default also compares private attributes, so a spec that
        had coerced a category (and built its cache) differed from an
        identical fresh one.
        """
        if not isinstance(other, FeatureSpec):
            return NotImplemented
        return type(self) is type(other) and self._identity() == other._identity()

    def __hash__(self) -> int:
        """A hash of the fields, consistent with :meth:`__eq__`."""
        return hash((type(self).__qualname__, self._identity()))

    @model_serializer(mode="wrap")
    def _omit_default_availability(self, handler: SerializerFunctionWrapHandler) -> Any:
        """Leave ``availability`` out of dumps (and so digests) at ``"at_origin"``.

        ``availability`` was added after feature schemas had been bound to
        digests in model bundles. Omitting the default keeps every existing
        schema byte-identical, so stored digests still match; a feature known
        in the future is included and changes the digest, as it changes what
        the model may read.
        """
        data = handler(self)
        if self.availability == "at_origin" and isinstance(data, dict):
            data.pop("availability", None)
        return data

    @model_validator(mode="after")
    def coherent(self) -> Self:
        """Categorical settings only on categoricals; a fill value only with ``fill``."""
        if self.dtype == "categorical":
            if not self.allowed_values:
                raise SafeValueError(f"{self.name}: a categorical feature needs allowed_values")
            keys = tuple(normalise_category(v) for v in self.allowed_values)
            if "" in keys:
                raise SafeValueError(f"{self.name}: allowed values need a letter or digit")
            distinct(keys, f"{self.name}: allowed values (after normalisation)")
            lookup = dict(zip(keys, self.allowed_values, strict=True))
            distinct(
                tuple(normalise_category(alias) for alias in self.aliases),
                f"{self.name}: aliases (after normalisation)",
            )
            for alias, target in self.aliases.items():
                if normalise_category(target) not in lookup:
                    raise ValueError(f"{self.name}: alias {alias!r} maps to undeclared {target!r}")
                existing = lookup.get(normalise_category(alias))
                if existing is not None and normalise_category(existing) != normalise_category(
                    target
                ):
                    raise ValueError(
                        f"{self.name}: alias {alias!r} is the declared value {existing!r}"
                    )
            if self.unknown_value is not None and self.unknown_value not in self.allowed_values:
                raise SafeValueError(f"{self.name}: unknown_value must be one of allowed_values")
        elif self.allowed_values or self.aliases or self.unknown_value is not None:
            raise ValueError(
                f"{self.name}: allowed_values, aliases and unknown_value are for categoricals"
            )
        if self.missing == "fill":
            if self.fill_value is None:
                raise SafeValueError(f"{self.name}: missing='fill' needs a fill_value")
            try:
                self.coerce(self.fill_value)
            except ValueError as exc:
                raise ValueError(f"{self.name}: fill_value {exc}") from None
        elif self.fill_value is not None:
            raise SafeValueError(f"{self.name}: fill_value is only used with missing='fill'")
        return self

    def _category(self, value: str) -> str:
        """The declared spelling ``value`` matches, directly or through an alias.

        Raises:
            ValueError: no declared value or alias matches and there is no
                ``unknown_value``.
        """
        lookup = self._lookup
        if lookup is None:
            # Normalised key -> declared spelling, built once (the spec is frozen).
            lookup = {normalise_category(alias): target for alias, target in self.aliases.items()}
            for declared in self.allowed_values:
                lookup[normalise_category(declared)] = declared
            for alias_key, target in list(lookup.items()):
                lookup[alias_key] = lookup.get(normalise_category(target), target)
            self._lookup = lookup
        found = lookup.get(normalise_category(value))
        if found is not None:
            return found
        if self.unknown_value is not None:
            return self.unknown_value
        raise ValueError(f"{_preview(value)} is not one of {list(self.allowed_values)}")

    def coerce(self, value: object) -> float | int | bool | str | datetime:
        """``value`` as this feature's dtype (a present value; see :meth:`is_missing`).

        Numbers are never parsed from strings and booleans are never numbers,
        so a type mix-up in a source is an error rather than a silent cast.

        Raises:
            ValueError: the value does not fit the dtype or allowed values.
        """
        if self.dtype == "float":
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise SafeValueError(f"expected a number, got {type(value).__name__}")
            try:
                number = float(value)
            except OverflowError:
                raise SafeValueError("is too large for a float") from None
            if not math.isfinite(number):
                raise SafeValueError("must be finite")
            return number
        if self.dtype == "integer":
            if isinstance(value, float) and value.is_integer():
                return int(value)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"expected a whole number, got {_preview(value)}")
            return value
        if self.dtype == "boolean":
            if not isinstance(value, bool):
                raise SafeValueError(f"expected true or false, got {type(value).__name__}")
            return value
        if self.dtype == "datetime":
            return _parse_datetime(value)
        if not isinstance(value, str):
            raise SafeValueError(f"expected text, got {type(value).__name__}")
        return self._category(value) if self.dtype == "categorical" else value

    def is_missing(self, value: object) -> bool:
        """Whether ``value`` counts as missing (None, NaN, or blank non-``string`` text)."""
        return _is_missing(value, self.dtype)


@dataclass(frozen=True)
class FeatureIssue:
    """One problem in one row: the row index, the field and why."""

    row: int
    field: str
    code: str
    message: str
    #: Whether ``message`` never quotes the input; only then does it reach an envelope.
    safe: bool = False

    def __str__(self) -> str:
        return f"row {self.row}: {self.field}: {self.message}"


class FeatureValidationError(ValueError):
    """Rows that do not match a :class:`FeatureSchema`; ``issues`` lists every problem."""

    def __init__(self, schema_id: str, issues: Sequence[FeatureIssue]) -> None:
        self.schema_id = schema_id
        self.issues = tuple(issues)
        shown = "; ".join(str(issue) for issue in self.issues[:10])
        more = f" (and {len(self.issues) - 10} more)" if len(self.issues) > 10 else ""
        super().__init__(f"{schema_id}: {len(self.issues)} invalid value(s): {shown}{more}")

    @property
    def fields(self) -> tuple[str, ...]:
        """The distinct offending fields, in first-seen order."""
        return tuple(dict.fromkeys(issue.field for issue in self.issues))

    def envelopes(self, request_id: str | None = None) -> tuple[ErrorEnvelope, ...]:
        """One :class:`ErrorEnvelope` per issue, ``field`` as ``rows[i].name``.

        A message that may quote the input (an unknown category, a malformed
        timestamp) becomes ``"invalid value"``; the code and field are kept.
        Messages and field paths are cut to the envelope's limits.
        """
        return tuple(
            ErrorEnvelope(
                code=issue.code,
                message=(issue.message if issue.safe else GENERIC_MESSAGE)[:2048],
                field=f"rows[{issue.row}].{issue.field}"[:256],
                request_id=request_id,
            )
            for issue in self.issues
        )


@dataclass(frozen=True)
class ValidatedFrame:
    """Rows that passed a :class:`FeatureSchema`, stored by column.

    ``columns`` holds each feature's values in row order (``None`` only for
    ``missing="keep"``). ``filled`` and ``normalised`` count, per feature, the
    values the missing policy filled and the categorical values whose spelling
    was changed, so a caller can report them. ``filled_by_row`` names, for
    each row in order, the features whose value was filled (schema order), so
    a caller can say which of its rows were completed and how.
    """

    schema_id: str
    schema_digest: str
    entity_keys: tuple[str, ...]
    event_times: tuple[datetime, ...]
    columns: Mapping[str, tuple[FeatureValue, ...]]
    filled: Mapping[str, int] = field(default_factory=dict)
    normalised: Mapping[str, int] = field(default_factory=dict)
    filled_by_row: tuple[tuple[str, ...], ...] = ()

    def __len__(self) -> int:
        return len(self.entity_keys)

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Feature names in schema order."""
        return tuple(self.columns)

    def column(self, name: str) -> tuple[FeatureValue, ...]:
        """The values of feature ``name``, in row order."""
        return self.columns[name]

    def rows(self) -> Iterator[dict[str, FeatureValue]]:
        """Each row as ``{feature: value}``, in schema order."""
        for index in range(len(self)):
            yield {name: values[index] for name, values in self.columns.items()}


class FeatureSchema(Contract):
    """Every feature a model reads, plus the entity key and the event time.

    ``entity_key`` identifies the row (an account id), ``event_time`` is when
    the features were true (for point-in-time joins); both are required in
    every row and are not features. ``extra_columns="reject"`` (the default)
    makes an undeclared column an error, which catches a misspelt feature
    that would otherwise silently count as missing.
    """

    kind: Literal["feature-schema"] = "feature-schema"
    schema_id: Identifier
    features: Annotated[tuple[FeatureSpec, ...], Field(min_length=1)]
    entity_key: ColumnName
    event_time: ColumnName
    extra_columns: Literal["reject", "ignore"] = "reject"

    @model_validator(mode="after")
    def coherent_columns(self) -> Self:
        """Feature names are unique and distinct from the key and time columns."""
        names = tuple(spec.name for spec in self.features)
        distinct(names, "feature names")
        if self.entity_key == self.event_time:
            raise SafeValueError("entity_key and event_time must be different columns")
        if clash := {self.entity_key, self.event_time} & set(names):
            raise SafeValueError(f"entity_key and event_time cannot be features: {sorted(clash)}")
        return self

    def feature(self, name: str) -> FeatureSpec:
        """The spec of feature ``name``.

        Raises:
            KeyError: no such feature.
        """
        for spec in self.features:
            if spec.name == name:
                return spec
        raise KeyError(name)

    def validate_rows(
        self,
        rows: Sequence[Mapping[str, object]],
        *,
        as_of: datetime | None = None,
    ) -> ValidatedFrame:
        """Check, normalise and fill ``rows`` against this schema.

        ``as_of`` (timezone-aware) is the event time of rows that carry none,
        such as a serving request scored now; without it a row with no event
        time is invalid.

        Raises:
            FeatureValidationError: one or more values are invalid; every
                problem is listed with its row and field.
        """
        default_time = _parse_datetime(as_of) if as_of is not None else None
        declared = {spec.name for spec in self.features} | {self.entity_key, self.event_time}
        issues: list[FeatureIssue] = []
        keys: list[str] = []
        times: list[datetime] = []
        values: dict[str, list[FeatureValue]] = {spec.name: [] for spec in self.features}
        filled = dict.fromkeys(values, 0)
        normalised = dict.fromkeys(values, 0)
        filled_by_row: list[tuple[str, ...]] = []
        for index, row in enumerate(rows):
            if not isinstance(row, Mapping):
                issues.append(
                    FeatureIssue(index, "*", "INVALID_ROW", "a row must be a mapping", safe=True)
                )
                continue
            if self.extra_columns == "reject":
                for name in row:
                    if name not in declared:
                        issues.append(
                            FeatureIssue(
                                index,
                                str(name)[:128],
                                "UNDECLARED_FIELD",
                                "is not in the schema",
                                safe=True,
                            )
                        )
            key = row.get(self.entity_key)
            if isinstance(key, bool) or not isinstance(key, str | int) or not str(key).strip():
                issues.append(
                    FeatureIssue(
                        index,
                        self.entity_key,
                        "MISSING_ENTITY_KEY",
                        "a non-empty id is required",
                        safe=True,
                    )
                )
            else:
                keys.append(str(key))
            raw_time = row.get(self.event_time)
            if _is_missing(raw_time, "datetime"):
                if default_time is None:
                    issues.append(
                        FeatureIssue(
                            index,
                            self.event_time,
                            "MISSING_EVENT_TIME",
                            "a timestamp is required",
                            safe=True,
                        )
                    )
                else:
                    times.append(default_time)
            else:
                try:
                    times.append(_parse_datetime(raw_time))
                except ValueError as exc:
                    issues.append(
                        FeatureIssue(
                            index,
                            self.event_time,
                            "INVALID_VALUE",
                            str(exc),
                            safe=isinstance(exc, SafeValueError),
                        )
                    )
            row_filled: list[str] = []
            for spec in self.features:
                raw = row.get(spec.name)
                if spec.is_missing(raw):
                    if spec.missing == "reject":
                        issues.append(
                            FeatureIssue(
                                index, spec.name, "MISSING_VALUE", "a value is required", safe=True
                            )
                        )
                    elif spec.missing == "fill":
                        values[spec.name].append(spec.coerce(spec.fill_value))
                        filled[spec.name] += 1
                        row_filled.append(spec.name)
                    else:
                        values[spec.name].append(None)
                    continue
                try:
                    value = spec.coerce(raw)
                except ValueError as exc:
                    code = "UNKNOWN_CATEGORY" if spec.dtype == "categorical" else "INVALID_VALUE"
                    issues.append(
                        FeatureIssue(
                            index, spec.name, code, str(exc), safe=isinstance(exc, SafeValueError)
                        )
                    )
                    continue
                if spec.dtype == "categorical" and value != raw:
                    normalised[spec.name] += 1
                values[spec.name].append(value)
            filled_by_row.append(tuple(row_filled))
        if issues:
            raise FeatureValidationError(self.schema_id, issues)
        return ValidatedFrame(
            schema_id=self.schema_id,
            schema_digest=self.digest(),
            entity_keys=tuple(keys),
            event_times=tuple(times),
            columns=MappingProxyType({name: tuple(column) for name, column in values.items()}),
            filled=MappingProxyType({k: v for k, v in filled.items() if v}),
            normalised=MappingProxyType({k: v for k, v in normalised.items() if v}),
            filled_by_row=tuple(filled_by_row),
        )
