"""FeatureSchema: one validation path for training and serving (ML-4)."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta, timezone
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from jsonschema import Draft202012Validator
from ml_contracts import (
    ErrorEnvelope,
    FeatureSchema,
    FeatureSpec,
    FeatureValidationError,
    load_contract,
    normalise_category,
)
from ml_contracts.serialization import CONTRACT_TYPES, schema_document
from pydantic import ValidationError

if TYPE_CHECKING:
    from conftest import UntypedCall

AT = datetime(2026, 11, 1, tzinfo=UTC)
INDUSTRIES = ("software", "professional_services", "manufacturing", "other")


def schema(**overrides: Any) -> FeatureSchema:
    features = overrides.pop(
        "features",
        (
            FeatureSpec(
                name="industry",
                dtype="categorical",
                allowed_values=INDUSTRIES,
                aliases={"SaaS": "software"},
            ),
            FeatureSpec(
                name="employees", dtype="integer", unit="employees", missing="fill", fill_value=250
            ),
            FeatureSpec(name="fit", dtype="float", unit="ratio", missing="keep"),
            FeatureSpec(name="is_customer", dtype="boolean"),
        ),
    )
    return FeatureSchema(
        schema_id="account-scoring.v1",
        features=features,
        entity_key="account_id",
        event_time="as_of",
        **overrides,
    )


def row(**values: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "account_id": "A1",
        "as_of": AT.isoformat(),
        "industry": "software",
        "employees": 120,
        "fit": 0.4,
        "is_customer": False,
    }
    base.update(values)
    return {k: v for k, v in base.items() if v is not _ABSENT}


_ABSENT = object()


# --------------------------------------------------------------------------- #
# Categorical normalisation (ML-4: "Software" and "professional-services"
# both encoded as all zeros)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("raw", "declared"),
    [
        ("Software", "software"),
        ("  SOFTWARE ", "software"),
        ("professional-services", "professional_services"),
        ("Professional Services", "professional_services"),
        ("professional__services", "professional_services"),
        ("saas", "software"),  # an alias, matched after normalisation too
    ],
)
def test_categorical_values_normalise_to_the_declared_spelling(raw: str, declared: str) -> None:
    frame = schema().validate_rows([row(industry=raw)])
    assert frame.column("industry") == (declared,)
    assert frame.normalised == {"industry": 1}


def test_letters_in_any_script_are_kept() -> None:
    assert normalise_category(" 東京 ") == "東京"
    assert normalise_category("São-Paulo") == "são_paulo"
    spec = FeatureSpec(name="city", dtype="categorical", allowed_values=("東京", "大阪"))
    assert spec.coerce("大阪") == "大阪"


def test_huge_numbers_and_long_values_are_row_issues() -> None:
    with pytest.raises(FeatureValidationError) as err:
        schema().validate_rows([row(fit=10**400, industry="x" * 5000, **{"y" * 400: 1})])
    assert {issue.field for issue in err.value.issues} == {"fit", "industry", "y" * 128}
    envelopes = err.value.envelopes()
    assert all(len(e.message) <= 2048 and len(e.field or "") <= 256 for e in envelopes)


def test_a_spec_cannot_be_changed_after_it_is_built(call_untyped: UntypedCall) -> None:
    """A spec cannot be changed after it is built."""
    spec = FeatureSpec(
        name="industry",
        dtype="categorical",
        allowed_values=("software", "other"),
        aliases={"SaaS": "software"},
    )
    assert spec.coerce("saas") == "software"  # the lookup is now in use
    with pytest.raises(TypeError):
        spec.aliases["SaaS"] = "other"
    with pytest.raises(AttributeError):
        spec.aliases.clear()
    # Reassigning a read-only field is a type error too; check the runtime refusal.
    for name, value in (("aliases", {"SaaS": "other"}), ("allowed_values", ("other",))):
        with pytest.raises(ValidationError, match="frozen"):
            call_untyped(setattr, spec, name, value)
    assert isinstance(spec.allowed_values, tuple)
    assert spec.coerce("saas") == "software"


def test_immutable_aliases_serialise_as_before() -> None:
    spec = FeatureSpec(
        name="industry", dtype="categorical", allowed_values=("a", "b"), aliases={"x": "a"}
    )
    dumped = spec.model_dump(mode="json")
    assert dumped["aliases"] == {"x": "a"} and type(dumped["aliases"]) is dict
    assert json.loads(spec.model_dump_json())["aliases"] == {"x": "a"}
    again = FeatureSpec.model_validate_json(spec.model_dump_json())
    assert again == spec and again.digest() == spec.digest()
    wrapped = FeatureSchema(
        schema_id="s", entity_key="k", event_time="t", features=(spec,)
    )  # revalidating the nested spec accepts its own immutable mapping
    assert wrapped.features[0].aliases == {"x": "a"}


def test_the_category_lookup_is_built_once_per_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    from ml_contracts import features

    contract = schema()
    contract.validate_rows([row()])  # warm the lookup
    calls = 0
    real = features.normalise_category

    def counting(value: str) -> str:
        nonlocal calls
        calls += 1
        return real(value)

    monkeypatch.setattr(features, "normalise_category", counting)
    contract.validate_rows([row(industry="Other") for _ in range(50)])
    fifty = calls
    calls = 0
    contract.validate_rows([row(industry="Other") for _ in range(100)])
    # One normalisation per value, none per declared value; the rest is the
    # fixed cost of the schema digest, the same for any number of rows.
    assert calls - fifty == 50


def test_unknown_category_is_an_error_naming_the_field() -> None:
    with pytest.raises(FeatureValidationError, match="industry") as err:
        schema().validate_rows([row(industry="aerospace")])
    (issue,) = err.value.issues
    assert (issue.row, issue.field, issue.code) == (0, "industry", "UNKNOWN_CATEGORY")


def test_unknown_category_maps_to_a_declared_catch_all() -> None:
    spec = FeatureSpec(
        name="industry", dtype="categorical", allowed_values=INDUSTRIES, unknown_value="other"
    )
    frame = schema(features=(spec,), extra_columns="ignore").validate_rows(
        [row(industry="aerospace")]
    )
    assert frame.column("industry") == ("other",)


@given(st.text(min_size=1, max_size=30))
def test_normalisation_is_idempotent(text: str) -> None:
    once = normalise_category(text)
    assert normalise_category(once) == once


@given(st.sampled_from(INDUSTRIES), st.sampled_from(["upper", "title", "dash", "space"]))
def test_any_spelling_of_a_declared_value_is_accepted(declared: str, style: str) -> None:
    spelling = {
        "upper": declared.upper(),
        "title": declared.title(),
        "dash": declared.replace("_", "-"),
        "space": f"  {declared.replace('_', ' ')}  ",
    }[style]
    frame = schema().validate_rows([row(industry=spelling)])
    assert frame.column("industry") == (declared,)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"allowed_values": ()}, "needs allowed_values"),
        ({"allowed_values": ("Software", "software")}, "unique"),
        ({"allowed_values": ("a", "--")}, "letter or digit"),
        ({"allowed_values": ("a",), "aliases": {"x": "b"}}, "undeclared"),
        ({"allowed_values": ("a", "b"), "aliases": {"A": "b"}}, "declared value"),
        ({"allowed_values": ("a", "b"), "aliases": {"SaaS": "a", "saas": "b"}}, "aliases"),
        ({"allowed_values": ("a",), "unknown_value": "z"}, "unknown_value"),
    ],
)
def test_categorical_spec_is_checked(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        FeatureSpec(name="industry", dtype="categorical", **kwargs)


def test_categorical_settings_are_rejected_on_other_dtypes() -> None:
    with pytest.raises(ValidationError, match="for categoricals"):
        FeatureSpec(name="employees", dtype="integer", allowed_values=("a",))


# --------------------------------------------------------------------------- #
# Missing policy: declared, never a hard-coded constant
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("missing", [_ABSENT, None, math.nan, "", "   "])
def test_fill_policy_uses_the_declared_value(missing: object) -> None:
    frame = schema().validate_rows([row(employees=missing)])
    assert frame.column("employees") == (250,)
    assert frame.filled == {"employees": 1}


def test_each_row_names_the_features_its_fill_policy_filled() -> None:
    """``filled_by_row`` names, per row and in schema order, the values that were filled."""
    many = schema(
        features=(
            FeatureSpec(name="employees", dtype="integer", missing="fill", fill_value=250),
            FeatureSpec(name="fit", dtype="float", missing="fill", fill_value=0.5),
            FeatureSpec(name="score", dtype="float", missing="keep"),
        )
    )
    rows: list[dict[str, object]] = [
        {"account_id": "A1", "as_of": AT.isoformat(), "employees": 9, "fit": 0.1, "score": 1.0},
        {"account_id": "A2", "as_of": AT.isoformat(), "score": None},
        {"account_id": "A3", "as_of": AT.isoformat(), "employees": 4},
    ]

    frame = many.validate_rows(rows)

    # A kept gap (score) is not a fill; only a declared fill value is reported.
    assert frame.filled_by_row == ((), ("employees", "fit"), ("fit",))
    assert frame.filled == {"employees": 1, "fit": 2}


@pytest.mark.parametrize("missing", [_ABSENT, None, math.nan])
def test_keep_policy_passes_none(missing: object) -> None:
    frame = schema().validate_rows([row(fit=missing)])
    assert frame.column("fit") == (None,)
    assert frame.filled == {}


@pytest.mark.parametrize("missing", [_ABSENT, None, ""])
def test_reject_policy_is_the_default_and_names_the_field(missing: object) -> None:
    assert FeatureSpec(name="x", dtype="float").missing == "reject"
    with pytest.raises(FeatureValidationError) as err:
        schema().validate_rows([row(industry=missing)])
    assert err.value.fields == ("industry",)
    assert err.value.issues[0].code == "MISSING_VALUE"


def test_a_blank_string_feature_is_a_value_not_missing() -> None:
    spec = FeatureSpec(name="note", dtype="string")
    frame = schema(features=(spec,)).validate_rows(
        [{"account_id": "A", "as_of": AT.isoformat(), "note": ""}]
    )
    assert frame.column("note") == ("",)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"dtype": "float", "missing": "fill"}, "needs a fill_value"),
        ({"dtype": "float", "missing": "keep", "fill_value": 1.0}, "only used with"),
        ({"dtype": "float", "missing": "fill", "fill_value": "1.0"}, "fill_value"),
        ({"dtype": "integer", "missing": "fill", "fill_value": 1.5}, "whole number"),
        ({"dtype": "boolean", "missing": "fill", "fill_value": 1}, "true or false"),
        (
            {
                "dtype": "categorical",
                "allowed_values": ("a",),
                "missing": "fill",
                "fill_value": "b",
            },
            "not one of",
        ),
    ],
)
def test_fill_value_must_fit_the_feature(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        FeatureSpec(name="x", **kwargs)


# --------------------------------------------------------------------------- #
# Types, keys, time, and errors that name every field
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("employees", "120"),  # numbers are never parsed from text
        ("employees", True),  # booleans are never numbers
        ("employees", 1.5),
        ("fit", math.inf),
        ("fit", "0.4"),
        ("is_customer", 1),
        ("industry", 3),
        ("as_of", "2026-11-01T00:00:00"),  # naive timestamps are ambiguous
        ("as_of", "yesterday"),
    ],
)
def test_invalid_values_raise_with_the_field_name(field: str, value: object) -> None:
    with pytest.raises(FeatureValidationError, match=field) as err:
        schema().validate_rows([row(**{field: value})])
    assert err.value.fields == (field,)


def test_every_problem_is_reported_with_its_row() -> None:
    rows = [row(), row(industry="aerospace", fit="x"), row(account_id="", extra=1)]
    with pytest.raises(FeatureValidationError) as err:
        schema().validate_rows(rows)
    found = {(issue.row, issue.field, issue.code) for issue in err.value.issues}
    assert found == {
        (1, "industry", "UNKNOWN_CATEGORY"),
        (1, "fit", "INVALID_VALUE"),
        (2, "account_id", "MISSING_ENTITY_KEY"),
        (2, "extra", "UNDECLARED_FIELD"),
    }
    envelopes = err.value.envelopes(request_id="req-1")
    assert all(isinstance(e, ErrorEnvelope) and e.request_id == "req-1" for e in envelopes)
    assert {e.field for e in envelopes} >= {"rows[1].industry", "rows[2].extra"}


def test_extra_columns_can_be_ignored() -> None:
    frame = schema(extra_columns="ignore").validate_rows([row(name="Acme")])
    assert "name" not in frame.feature_names


def test_integral_floats_are_integers_and_ints_are_floats() -> None:
    frame = schema().validate_rows([row(employees=120.0, fit=1)])
    assert frame.column("employees") == (120,) and isinstance(frame.column("employees")[0], int)
    assert frame.column("fit") == (1.0,) and isinstance(frame.column("fit")[0], float)


def test_event_time_defaults_only_to_an_explicit_as_of() -> None:
    with pytest.raises(FeatureValidationError, match="as_of"):
        schema().validate_rows([row(as_of=_ABSENT)])
    frame = schema().validate_rows([row(as_of=_ABSENT)], as_of=AT)
    assert frame.event_times == (AT,)
    with pytest.raises(ValueError, match="timezone-aware"):
        schema().validate_rows([row()], as_of=datetime(2026, 1, 1))


def test_offset_timestamps_are_kept_aware() -> None:
    local = datetime(2026, 11, 1, 9, tzinfo=timezone(timedelta(hours=-5)))
    frame = schema().validate_rows([row(as_of=local.isoformat())])
    assert frame.event_times == (local,)


def test_frame_rows_and_lineage() -> None:
    contract = schema()
    frame = contract.validate_rows([row(account_id="A1"), row(account_id=7, fit=None)])
    assert len(frame) == 2 and frame.entity_keys == ("A1", "7")
    assert list(frame.rows())[1] == {
        "industry": "software",
        "employees": 120,
        "fit": None,
        "is_customer": False,
    }
    assert frame.schema_digest == contract.digest()
    assert isinstance(frame.columns, MappingProxyType)  # read-only


def test_schema_structure_is_checked() -> None:
    spec = FeatureSpec(name="fit", dtype="float")
    with pytest.raises(ValidationError, match="unique"):
        schema(features=(spec, spec))
    with pytest.raises(ValidationError, match="cannot be features"):
        schema(features=(FeatureSpec(name="account_id", dtype="string"),))
    with pytest.raises(ValidationError, match="different columns"):
        FeatureSchema(schema_id="s", features=(spec,), entity_key="t", event_time="t")
    with pytest.raises(ValidationError):
        FeatureSchema(schema_id="s", features=(), entity_key="k", event_time="t")
    with pytest.raises(KeyError):
        schema().feature("nope")


# --------------------------------------------------------------------------- #
# Serialisation
# --------------------------------------------------------------------------- #


def test_json_round_trip_and_digest_are_stable() -> None:
    contract = schema()
    text = contract.model_dump_json()
    again = load_contract("feature-schema", text)
    assert again == contract and again.digest() == contract.digest()


def test_packaged_schema_validates_a_dump() -> None:
    document = json.loads(schema_document("feature-schema"))
    Draft202012Validator(document).validate(json.loads(schema().model_dump_json()))
    assert CONTRACT_TYPES["feature-schema"] is FeatureSchema
