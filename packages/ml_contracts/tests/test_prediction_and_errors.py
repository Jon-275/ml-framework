"""PredictionRecord (ARC-15) and ErrorEnvelope."""

from __future__ import annotations

import json
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from jsonschema import Draft202012Validator
from ml_contracts import ErrorEnvelope, PredictionReason, PredictionRecord, load_contract
from ml_contracts.serialization import schema_document
from pydantic import BaseModel, ValidationError


def record(**overrides: Any) -> PredictionRecord:
    values: dict[str, Any] = {
        "entity_id": "001A",
        "score": 0.82,
        "model_version": "account-scoring@3",
        "calibrated": True,
        "band": "A",
        "reasons": (
            PredictionReason(feature="employees", contribution=0.3),
            PredictionReason(feature="industry", contribution=-0.1, detail="software"),
        ),
    }
    values.update(overrides)
    return PredictionRecord(**values)


def test_probability_is_only_exposed_when_calibrated() -> None:
    assert record().probability == 0.82
    rule = record(score=73.5, calibrated=False, band=None)
    assert rule.probability is None and rule.score == 73.5


@pytest.mark.parametrize("score", [-0.01, 1.01, 73.0])
def test_a_calibrated_score_must_be_a_probability(score: float) -> None:
    with pytest.raises(ValidationError, match=r"\[0, 1\]"):
        record(score=score)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"score": float("nan")}, "finite"),
        ({"model_version": ""}, "model_version"),
        ({"model_version": "has space"}, "model_version"),
        ({"band": ""}, "band"),
        ({"score": "0.8"}, "score"),
        ({"calibrated": 1}, "calibrated"),
        ({"entity_id": ""}, "entity_id"),
        (
            {
                "reasons": (
                    PredictionReason(feature="a", contribution=0.1),
                    PredictionReason(feature="b", contribution=0.5),
                )
            },
            "ordered",
        ),
        (
            {
                "reasons": (
                    PredictionReason(feature="a", contribution=0.5),
                    PredictionReason(feature="a", contribution=0.1),
                )
            },
            "unique",
        ),
    ],
)
def test_invalid_records_name_the_field(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        record(**overrides)


@given(
    score=st.floats(min_value=0, max_value=1),
    calibrated=st.booleans(),
    band=st.none() | st.sampled_from(["A", "B", "high"]),
    contributions=st.lists(
        st.floats(min_value=-5, max_value=5, allow_nan=False), max_size=5, unique=True
    ),
)
def test_json_round_trip(
    score: float, calibrated: bool, band: str | None, contributions: list[float]
) -> None:
    ordered = sorted(contributions, key=abs, reverse=True)
    reasons = tuple(
        PredictionReason(feature=f"f{i}", contribution=c) for i, c in enumerate(ordered)
    )
    value = record(score=score, calibrated=calibrated, band=band, reasons=reasons)
    again = load_contract("prediction", value.model_dump_json())
    assert again == value and again.digest() == value.digest()


def test_error_envelope_round_trip_and_code_shape() -> None:
    error = ErrorEnvelope(
        code="MISSING_VALUE", message="a value is required", field="rows[0].x", request_id="r"
    )
    assert load_contract("error", error.model_dump_json()) == error
    for bad in ("missing_value", "1BAD", "", "X" * 65):
        with pytest.raises(ValidationError, match="code"):
            ErrorEnvelope(code=bad, message="m")
    with pytest.raises(ValidationError, match="message"):
        ErrorEnvelope(code="X", message="")
    assert ErrorEnvelope(code="X", message="m").field is None


class _Payload(BaseModel):
    rows: list[dict[str, float]]


def test_envelopes_from_a_validation_error_have_paths_and_no_input() -> None:
    with pytest.raises(ValidationError) as err:
        _Payload.model_validate({"rows": [{"fit": 0.1}, {"fit": "secret-value"}]})
    (envelope,) = ErrorEnvelope.from_validation_error(err.value, request_id="req-9")
    assert envelope.field == "rows[1].fit"
    assert envelope.code == "INVALID_FLOAT_PARSING"
    assert envelope.request_id == "req-9"
    assert "secret-value" not in envelope.model_dump_json()


@pytest.mark.parametrize("name", ["prediction", "error"])
def test_packaged_schemas_validate_dumps(name: str) -> None:
    value = record() if name == "prediction" else ErrorEnvelope(code="X", message="m")
    Draft202012Validator(json.loads(schema_document(name))).validate(
        json.loads(value.model_dump_json())
    )
