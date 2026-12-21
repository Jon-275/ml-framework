"""1.0.0 call shapes and saved identities before changing submission handling."""

import csv
import hashlib
import inspect
import json
from importlib import import_module
from operator import attrgetter
from pathlib import Path

import pytest
from ml_adapters.registry import ReleaseReceipt
from ml_contracts import ErrorEnvelope, ModelContract
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures"
MODEL = ROOT / "models/synthetic-renewal/logistic-regression.json"
MODEL_DIGEST = "374518a6daaa0f316b72a6aa0d61f2047f11cd9360e9c4de94a4d2783bddab82"


def test_documented_calls_and_compatibility_imports() -> None:
    """Pin argument names, order, kinds and defaults at the original caller paths."""
    inventory = FIXTURES / "calls-1.0.tsv"
    # Document paths identify the original calls. Pin all rows, including their provenance.
    assert hashlib.sha256(inventory.read_bytes()).hexdigest() == (
        "8bd5aeead8d004096657f9fa47bf11c212d2d5637390083e7a815b8e6b143b44"
    )
    with inventory.open(encoding="utf-8") as stream:
        calls = list(csv.DictReader(stream, delimiter="\t"))
    imports = FIXTURES / "consumer-imports.csv"
    with imports.open(encoding="utf-8") as stream:
        compatible = {
            (row["module"], name) for row in csv.DictReader(stream) for name in row["names"].split()
        }
    assert len(calls) == 128 == len({(item["module"], item["name"]) for item in calls})
    assert sum(ROOT / item["source"] == imports for item in calls) == 10
    for item in calls:
        source = ROOT / item["source"]
        if source == imports:
            assert (item["module"], item["name"]) in compatible
        elif not source.is_relative_to(ROOT / "docs"):
            assert source.parent == ROOT / "examples" and source.is_file(), item
        call = attrgetter(item["name"])(import_module(item["module"]))
        signature = inspect.signature(call)
        parameters = [
            p.replace(annotation=inspect.Parameter.empty) for p in signature.parameters.values()
        ]
        assert str(inspect.Signature(parameters)) == item["signature"], item


def test_historical_release_still_binds_the_same_model() -> None:
    """Check saved evidence without authorizing the historical draft."""
    sample = json.loads((FIXTURES / "legacy-release.json").read_bytes())
    receipt = ReleaseReceipt.model_validate_json(json.dumps(sample["receipt"]))
    assert receipt.digest() == "29a32397ba86edc153ca618a77e3da67d9cb098cf8bd3f6769a499776360aa5b"
    assert receipt.candidate is not None
    model = ModelContract.model_validate_json(MODEL.read_bytes())
    assert receipt.candidate.model == model
    assert model.digest() == MODEL_DIGEST
    assert ModelContract.model_validate_json(model.model_dump_json()).digest() == MODEL_DIGEST


def test_omitted_model_defaults_and_validation_error() -> None:
    """Old JSON omitting optional fields and a rejected capability keep their meanings."""
    raw = json.loads(MODEL.read_bytes())
    for name in ("schema_version", "lifecycle", "forecast", "baseline_artifact_ref"):
        del raw[name]
    del raw["algorithm"]["parameters"]
    model = ModelContract.model_validate_json(json.dumps(raw))
    assert model.schema_version == "0.1.0" and model.lifecycle == "draft"
    assert model.forecast is None and model.baseline_artifact_ref is None
    assert model.algorithm.parameters == {}
    assert model.digest() == "fe4da003a8be0f1b5669f33967dc282e76bbf0479e7288b253bc99db77000b22"
    assert ModelContract.model_validate_json(model.model_dump_json()) == model

    raw["algorithm"]["capabilities"] = ["predict_proba"]
    with pytest.raises(ValidationError) as failure:
        ModelContract.model_validate_json(json.dumps(raw))
    assert ErrorEnvelope.from_validation_error(failure.value, "trial") == (
        ErrorEnvelope(
            code="INVALID_VALUE_ERROR",
            message="invalid value",
            field="algorithm",
            request_id="trial",
        ),
    )


def test_nested_edit_changes_the_prepared_contract() -> None:
    """Characterize caller edits during preparation on one disposable model."""
    raw = json.loads(MODEL.read_bytes())
    raw["algorithm"]["parameters"]["options"] = [{"weights": [1, 2]}]
    model = ModelContract.model_validate_json(json.dumps(raw))
    before = model.model_dump_json()
    digest = model.digest()
    options = model.algorithm.parameters["options"]
    assert isinstance(options, list) and isinstance(options[0], dict)
    weights = options[0]["weights"]
    assert isinstance(weights, list)
    weights.append(3)
    edited = model.digest()
    assert edited != digest
    options[0]["normalize"] = True
    assert model.digest() != edited
    assert ModelContract.model_validate_json(before).digest() == digest
    assert json.loads(model.model_dump_json())["algorithm"]["parameters"]["options"] == [
        {"weights": [1, 2, 3], "normalize": True}
    ]


def test_guided_calls_have_help() -> None:
    """Users following a guide can inspect each documented call in Python."""
    with (FIXTURES / "calls-1.0.tsv").open(encoding="utf-8") as stream:
        calls = list(csv.DictReader(stream, delimiter="\t"))
    missing = [
        item["name"]
        for item in calls
        if item["source"] != "tests/fixtures/consumer-imports.csv"
        and not inspect.getdoc(attrgetter(item["name"])(import_module(item["module"])))
    ]
    assert not missing, ", ".join(missing)
