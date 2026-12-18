from __future__ import annotations

import copy
import json
from datetime import UTC, datetime, timedelta
from importlib.resources import files
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator, FormatChecker
from ml_contracts import (
    DatasetSpec,
    DataSnapshotRef,
    ModelContract,
    PromotionPolicy,
    canonical_digest,
)
from ml_contracts.cli import main
from ml_contracts.serialization import CONTRACT_TYPES, schema_document
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def model_data() -> dict[str, Any]:
    """The example electricity model contract, as raw JSON to edit."""
    data: dict[str, Any] = json.loads(
        (ROOT / "examples/contracts/electricity-model.json").read_text()
    )
    return data


def parse(data: dict[str, Any]) -> ModelContract:
    return ModelContract.model_validate_json(json.dumps(data))


def test_draft_is_structurally_valid_but_not_activation(model_data: dict[str, Any]) -> None:
    model = parse(model_data)
    assert model.activation_gaps()
    assert "frozen baseline missing" in model.activation_gaps()
    assert parse(json.loads(model.model_dump_json())).digest() == model.digest()


@pytest.mark.parametrize("field,value", [("schema_version", "9.0"), ("unknown_field", 3)])
def test_unknown_schema_and_fields_fail(
    model_data: dict[str, Any],
    field: str,
    value: object,
) -> None:
    model_data[field] = value
    with pytest.raises(ValidationError):
        parse(model_data)


@pytest.mark.parametrize(
    "change",
    [
        "target_feature",
        "future_leakage",
        "duplicate_column",
        "unknown_column",
        "missing_time",
        "wrong_time_type",
        "nullable_key",
        "no_train_rows",
        "missing_series_key",
        "random_forecast",
        "missing_capability",
        "wrong_task",
        "zero_horizon",
        "string_horizon",
        "boolean_horizon",
        "duplicate_seasonality",
    ],
)
def test_reject_incoherent_configs(model_data: dict[str, Any], change: str) -> None:
    dataset = model_data["dataset"]
    if change == "target_feature":
        dataset["features"].append("load_kw")
    elif change == "future_leakage":
        model_data["forecast"]["future_features"] = ["lag_24"]
    elif change == "duplicate_column":
        dataset["columns"].append(copy.deepcopy(dataset["columns"][0]))
    elif change == "unknown_column":
        dataset["features"].append("secret_future")
    elif change == "missing_time":
        dataset["time_column"] = None
    elif change == "wrong_time_type":
        dataset["columns"][1]["dtype"] = "string"
    elif change == "nullable_key":
        dataset["columns"][0]["nullable"] = True
    elif change == "no_train_rows":
        dataset["split"].update(validation_fraction=0.6, test_fraction=0.5)
    elif change == "missing_series_key":
        dataset["primary_key"] = ["timestamp"]
    elif change == "random_forecast":
        dataset["split"]["strategy"] = "random"
    elif change == "missing_capability":
        model_data["algorithm"]["capabilities"] = ["predict"]
    elif change == "wrong_task":
        model_data["algorithm"].update(task="regression", capabilities=["predict"])
    elif change in ("zero_horizon", "string_horizon", "boolean_horizon"):
        model_data["forecast"]["horizon"] = {
            "zero_horizon": 0,
            "string_horizon": "24",
            "boolean_horizon": True,
        }[change]
    elif change == "duplicate_seasonality":
        model_data["forecast"]["seasonal_periods"] = [24, 24]
    with pytest.raises(ValidationError):
        parse(model_data)


def test_development_requires_baseline_and_policy(model_data: dict[str, Any]) -> None:
    model_data["lifecycle"] = "development"
    with pytest.raises(ValidationError, match="baseline"):
        parse(model_data)
    model_data["baseline_artifact_ref"] = "artifacts/baseline.json"
    with pytest.raises(ValidationError, match="policy"):
        parse(model_data)
    model_data["promotion_policy_ref"] = "electricity-v1"
    assert parse(model_data).activation_gaps() == ("frozen baseline requires a sha256 digest",)
    model_data["baseline_artifact_ref"] = "sha256:" + "a" * 64
    assert parse(model_data).activation_gaps() == ()
    # Empty structural gaps are not evidence of actual activation.


def test_clustering_needs_no_labels_or_forecast(model_data: dict[str, Any]) -> None:
    model_data["dataset"]["target"] = None
    model_data["algorithm"].update(task="clustering", capabilities=["cluster"])
    model_data.pop("forecast")
    model = parse(model_data)
    assert model.dataset.target is None
    assert any("clustering" in gap for gap in model.activation_gaps())


def test_after_outcome_inputs_fail(model_data: dict[str, Any]) -> None:
    model_data["dataset"]["columns"][-1]["availability"] = "after_outcome"
    with pytest.raises(ValidationError, match="after the outcome"):
        parse(model_data)


def test_nonfinite_nested_parameters_fail(model_data: dict[str, Any]) -> None:
    model_data["algorithm"]["parameters"] = {"nested": {"bad": float("nan")}}
    with pytest.raises(ValidationError):
        parse(model_data)


def test_digest_order_and_changed_values(model_data: dict[str, Any]) -> None:
    assert canonical_digest({"x": 1, "y": 2}) == canonical_digest({"y": 2, "x": 1})
    first = parse(model_data).digest()
    model_data["algorithm"]["parameters"] = {"season_length": 24}
    assert parse(model_data).digest() != first


def snapshot(at: datetime) -> DataSnapshotRef:
    return DataSnapshotRef(
        snapshot_id="snapshot-1",
        dataset_digest="a" * 64,
        content_sha256="b" * 64,
        artifact_ref="snapshots/snapshot-1.parquet",
        source_version="source-v1",
        preparation_revision="draft-source",
        as_of=at,
        extracted_at=at,
        row_count=24,
    )


def test_snapshot_aware_time_order_and_normalized_digest() -> None:
    at = datetime(2026, 1, 1, tzinfo=UTC)
    first = snapshot(at)
    alternate = first.model_dump(mode="json")
    alternate["as_of"] = "2025-12-31T16:00:00-08:00"
    alternate["extracted_at"] = "2025-12-31T16:00:00-08:00"
    assert DataSnapshotRef.model_validate_json(json.dumps(alternate)).digest() == first.digest()
    with pytest.raises(ValidationError):
        snapshot(at.replace(tzinfo=None))
    alternate["as_of"] = (at + timedelta(days=1)).isoformat()
    with pytest.raises(ValidationError, match="extraction"):
        DataSnapshotRef.model_validate_json(json.dumps(alternate))


def test_schemas_are_packaged_and_match_models() -> None:
    for name, model in CONTRACT_TYPES.items():
        schema = json.loads(schema_document(name))
        Draft202012Validator.check_schema(schema)
        generated = model.model_json_schema()
        assert schema["properties"] == generated["properties"]
    assert files("ml_contracts").joinpath("py.typed").read_text() == "\n"


def test_json_schema_and_python_validate_example(model_data: dict[str, Any]) -> None:
    schema = json.loads(schema_document("model"))
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(model_data)
    assert isinstance(parse(model_data).dataset, DatasetSpec)


def test_cli_reports_draft_and_rejects_bad_json(
    tmp_path: Path,
    model_data: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "model.json"
    path.write_text(json.dumps(model_data))
    assert main(["validate", "model", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["valid"] and result["activation_verified"] is False
    model_data["forecast"]["horizon"] = "private-bad-input"
    path.write_text(json.dumps(model_data))
    assert main(["validate", "model", str(path)]) == 1
    assert "private-bad-input" not in capsys.readouterr().err
    path.write_text("{invalid")
    assert main(["validate", "model", str(path)]) == 1


def test_bad_policy_direction_fails() -> None:
    with pytest.raises(ValidationError, match="metric and direction"):
        PromotionPolicy(
            policy_id="p",
            model_id="m",
            task="classification",
            metric="average_precision",
            direction="minimize",
        )


@pytest.mark.parametrize(
    "payload",
    [
        '{"horizon": 24, "horizon": 48}',
        '{"outer": {"x": 1, "x": 2}}',
        '{"score": NaN}',
    ],
)
def test_external_loader_rejects_ambiguous_json(payload: str) -> None:
    from ml_contracts import load_contract

    with pytest.raises(ValueError):
        load_contract("forecast", payload)


def test_forecasting_target_must_be_numeric(model_data: dict[str, Any]) -> None:
    model_data["dataset"]["columns"][2]["dtype"] = "string"
    with pytest.raises(ValidationError, match="numeric target"):
        parse(model_data)


@pytest.mark.parametrize("name", ["policy", "evaluation", "decision"])
def test_a_versioned_contract_serves_its_current_and_earlier_schema(name: str) -> None:
    """``schema_document(name)`` is the packaged 0.2.0 schema; 0.1.0 stays readable."""
    current = json.loads(schema_document(name))
    assert current["$id"] == f"urn:ml-platform:contracts:{name}:0.2.0"
    assert set(current["properties"]["schema_version"]["enum"]) == {"0.1.0", "0.2.0"}
    earlier = json.loads(schema_document(name, "0.1.0"))
    assert earlier["$id"] == f"urn:ml-platform:contracts:{name}:0.1.0"
    with pytest.raises(ValueError, match="no published"):
        schema_document(name, "9.9.9")


def test_the_versioned_schemas_are_package_data() -> None:
    """The 0.2.0 files ship inside the ml_contracts package (hatch includes package files)."""
    folder = files("ml_contracts").joinpath("schemas")
    for name in ("policy", "evaluation", "decision"):
        for version in ("0.1.0", "0.2.0"):
            assert folder.joinpath(f"{name}-{version}.json").is_file(), (name, version)
