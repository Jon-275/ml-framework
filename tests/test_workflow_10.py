"""A complete draft is portable and grants no permission to execute."""

import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from ml_contracts import load_contract, schema_document
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "tests/fixtures/workflow/renewal.json"


def test_yaml() -> None:
    """Check the structural schema and both implicit and explicit defaults."""
    from ml_contracts.workflow import FitModel, WorkflowSpec

    data = json.loads(DRAFT.read_bytes())
    Draft202012Validator(json.loads(schema_document("workflow"))).validate(data)
    model = load_contract("workflow", DRAFT.read_bytes())
    assert isinstance(model, WorkflowSpec)
    assert isinstance(model.model, FitModel)
    assert model.model.algorithm == "sklearn.logistic-regression"
    for name in ("threads", "concurrency"):
        del data["execution"][name]
    del data["output"]["include_row_scores"]
    defaulted = load_contract("workflow", json.dumps(data))
    assert defaulted.digest() == model.digest()
    assert load_contract("workflow", model.model_dump_json()) == model


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("schema", "workflow/2"),
        ("model.task", "regression"),
        ("model.parameters.max_iter", True),
        ("model.parameters.max_iter", 0),
        ("model.parameters.other", 1),
        ("purpose.reviewer", "analyst"),
        ("execution.activate", True),
        ("data.source", "../example.csv"),
        ("data.source", "file:///example.csv"),
        ("data.target", "usage"),
        ("data.fields.2.source", "Renewed"),
        ("data.fields.2.available_at", "Mature"),
        ("data.key", ["renewed"]),
        ("split.validation_fraction", 0.81),
        ("evaluation.primary", "mae"),
        ("evaluation.direction", "minimize"),
        ("model.provider", "arbitrary"),
        ("model.algorithm", "os:exit"),
        ("data.cutoff", "2020-01-01"),
        ("data.cutoff", "2020-01-01T00:00:00+02:00"),
        ("data.totals.0.column", "missing"),
        ("evaluation.independent_unit", "usage"),
        ("output.destination", "../shared"),
        ("output.include_row_scores", True),
    ],
)
def test_invalid_draft(path: str, value: object) -> None:
    """Unknown keys, invalid identities and incompatible settings fail at the boundary."""
    data = json.loads(DRAFT.read_bytes())
    node: Any = data
    *parts, leaf = path.split(".")
    for key in parts:
        node = node[int(key)] if key.isdigit() else node[key]
    node[leaf] = value
    with pytest.raises(ValidationError):
        load_contract("workflow", json.dumps(data))


@pytest.mark.parametrize("value", [True, 1.0])
def test_no_coercion(value: object) -> None:
    """An integer control must never accept a boolean or numeric lookalike."""
    data = json.loads(DRAFT.read_bytes())
    data["execution"]["threads"] = value
    with pytest.raises(ValidationError):
        load_contract("workflow", json.dumps(data))


def test_private_error(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """Unknown field names and paths must stay out of terminal diagnostics."""
    from ml_contracts.cli import main

    source = tmp_path / "PRIVATE.json"
    source.write_text('{"PRIVATE":0}')
    assert main(["validate", "workflow", str(source)]) == 1
    assert "PRIVATE" not in capsys.readouterr().err
    assert main(["validate", "workflow", str(tmp_path / "PRIVATE")]) == 1
    assert "PRIVATE" not in capsys.readouterr().err


def test_request_binding() -> None:
    """Each accepted input is part of the stored request commitment."""
    from ml_contracts.workflow import RequestBinding

    payload = json.loads((DRAFT.parent / "binding.json").read_bytes())
    binding = RequestBinding.model_validate_json(json.dumps(payload))
    assert binding.config == load_contract("workflow", DRAFT.read_bytes()).digest()
    for key in ("config", "source", "snapshot", "runtime", "provider", "output_scope", "execution"):
        changed = RequestBinding.model_validate_json(json.dumps({**payload, key: "f" * 64}))
        assert binding.digest() != changed.digest()
