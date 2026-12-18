"""Shared strict validation and a versioned, project-specific JSON digest convention."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import UTC, date, datetime
from types import MappingProxyType
from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    PlainSerializer,
    model_validator,
)


class SafeValueError(ValueError):
    """A validation error whose message never quotes the input.

    Raise it, instead of ``ValueError``, from a validator whose message is
    fixed text or names only fields and declared settings. Only these
    messages (and pydantic's own) reach an
    :class:`~ml_contracts.errors.ErrorEnvelope`; any other custom message is
    replaced there by ``"invalid value"``, since it may quote a feature value,
    a credential or other personal data.
    """


Identifier = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_.-]{0,127}$")]
ColumnName = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
NonEmpty = Annotated[str, Field(min_length=1, max_length=2048)]


def _thaw(value: object) -> object:
    """A read-only mapping back as a dict, so a contract can revalidate its own value."""
    return dict(value) if isinstance(value, MappingProxyType) else value


def _freeze(value: dict[str, str]) -> Mapping[str, str]:
    """A validated dict as a read-only view, so a frozen contract stays unchanged."""
    return MappingProxyType(value)


#: A non-empty text-to-text mapping validated as a JSON object and stored read-only.
#: Item assignment raises ``TypeError``; dumps and JSON are a plain object.
FrozenTextMap = Annotated[
    dict[NonEmpty, NonEmpty],
    BeforeValidator(_thaw),
    AfterValidator(_freeze),
    PlainSerializer(dict, return_type=dict[str, str]),
]
PositiveInt = Annotated[int, Field(gt=0)]
Task = Literal["classification", "regression", "clustering", "forecasting"]


def _datetime_json(value: object) -> str:
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise SafeValueError("timestamps must be timezone-aware")
        return value.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")
    if isinstance(value, date):
        return value.isoformat()
    raise TypeError(f"unsupported canonical JSON value: {type(value).__name__}")


def canonical_digest(value: JsonValue) -> str:
    """Hash a finite JSON value with sorted keys and explicit project format identity.

    This is not RFC 8785. Numeric JSON types remain distinct (1 != 1.0).
    """
    payload = json.dumps(
        {"format": "ml-contract-json-v1", "value": value},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class ContractBase(BaseModel):
    """Strict, frozen, finite JSON with a digest; the subclass declares ``schema_version``.

    Almost every contract is a :class:`Contract` (schema 0.1.0). A contract
    whose schema moved on derives from this class, declares the versions it
    reads in ``schema_version`` and the one it writes in
    :attr:`CURRENT_SCHEMA_VERSION` (``gtm-demand-forecast`` reads 0.1.0 and
    0.2.0 and writes 0.2.0). A document without ``schema_version`` is 0.1.0,
    the version every contract started at, so old data is never reinterpreted.
    """

    #: The schema version this contract writes and publishes.
    CURRENT_SCHEMA_VERSION: ClassVar[str] = "0.1.0"
    #: Optional fields added after documents of this contract were recorded.
    #: While one holds its default it is left out of :meth:`digest`, so a
    #: document recorded before the field existed keeps the digest it was
    #: bound under (a run journal or a release). Once set, it is digested.
    DIGEST_OMITS_WHEN_UNSET: ClassVar[frozenset[str]] = frozenset()

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        allow_inf_nan=False,
        validate_default=True,
        revalidate_instances="always",
    )

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        """Refuse a :attr:`DIGEST_OMITS_WHEN_UNSET` name that is not an optional field.

        Raises:
            TypeError: a name is not a field of the contract, or has no default.
        """
        super().__pydantic_init_subclass__(**kwargs)
        for name in sorted(cls.DIGEST_OMITS_WHEN_UNSET):
            field = cls.model_fields.get(name)
            if field is None or field.is_required():
                raise TypeError(
                    f"{cls.__name__}.DIGEST_OMITS_WHEN_UNSET names {name!r}, "
                    "which is not an optional field"
                )

    @model_validator(mode="after")
    def finite_json(self) -> Self:
        """Refuse a value that has no finite JSON form."""
        # Also catches nonfinite values buried inside algorithm parameters.
        json.dumps(self.model_dump(mode="json"), allow_nan=False)
        return self

    def digest(self) -> str:
        """Revalidate nested values before binding the current contract bytes.

        Fields named in :attr:`DIGEST_OMITS_WHEN_UNSET` are left out while they
        hold their default, in this contract and in every contract nested in
        it (a field, or an item of a tuple, list or mapping field), so a
        document that embeds an older contract (a schedule's retraining
        policy) keeps the digest it was bound under too.
        """
        checked = type(self).model_validate_json(self.model_dump_json())
        dumped = checked.model_dump(mode="python")
        _omit_unset_defaults(checked, dumped)
        value: JsonValue = json.loads(json.dumps(dumped, default=_datetime_json, allow_nan=False))
        return canonical_digest(value)


def _omit_unset_defaults(contract: ContractBase, dumped: dict[str, Any]) -> None:
    """Delete each omittable field at its default from ``contract``'s dump, nested too."""
    for name in type(contract).model_fields:
        _omit_in_value(getattr(contract, name), dumped.get(name))
    fields = type(contract).model_fields
    for name in contract.DIGEST_OMITS_WHEN_UNSET:
        if name in dumped and dumped[name] == fields[name].get_default(call_default_factory=True):
            del dumped[name]


def _omit_in_value(value: Any, dumped: Any) -> None:
    """Apply :func:`_omit_unset_defaults` to the contracts inside one field's value."""
    if isinstance(value, ContractBase) and isinstance(dumped, dict):
        _omit_unset_defaults(value, dumped)
    elif isinstance(value, list | tuple) and isinstance(dumped, list | tuple):
        for item, item_dump in zip(value, dumped, strict=False):
            _omit_in_value(item, item_dump)
    elif isinstance(value, dict) and isinstance(dumped, dict):
        for key, item in value.items():
            _omit_in_value(item, dumped.get(key))


class Contract(ContractBase):
    """A contract at schema version 0.1.0."""

    schema_version: Literal["0.1.0"] = "0.1.0"


def distinct(values: tuple[str, ...], label: str) -> None:
    if len(values) != len(set(values)):
        raise SafeValueError(f"{label} must be unique")
