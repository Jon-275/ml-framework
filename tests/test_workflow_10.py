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


@pytest.mark.parametrize(
    "instant",
    [
        "760752000",
        "1994-02-09T00:00Z",
        "1994-02-09 00:00:00Z",
        "1994-02-09T00:00:00.0000009Z",
        "1994-02-09T00:00:00.0000000+00:00",
        "1994-02-09T00:00:00-00:00",
    ],
)
def test_exact_cutoff(instant: str) -> None:
    """Reject timestamps that could collapse onto an existing reservation."""
    from ml_contracts.workflow import RequestBinding

    data = json.loads(DRAFT.read_bytes())
    data["data"]["cutoff"] = instant
    with pytest.raises(ValidationError):
        load_contract("workflow", json.dumps(data))
    binding = json.loads((DRAFT.parent / "binding.json").read_bytes())
    binding["cutoff"] = instant
    with pytest.raises(ValidationError):
        RequestBinding.model_validate_json(json.dumps(binding))
    assert not Draft202012Validator(json.loads(schema_document("workflow"))).is_valid(data)


def test_typed_cutoff() -> None:
    """Preserve UTC datetime callers and every accepted microsecond in the binding."""
    from datetime import UTC, datetime

    from ml_contracts.workflow import RequestBinding

    payload = json.loads((DRAFT.parent / "binding.json").read_bytes())
    original = RequestBinding.model_validate_json(json.dumps(payload))
    typed = datetime(1994, 2, 9, tzinfo=UTC)
    assert RequestBinding(**{**payload, "cutoff": typed}).digest() == original.digest()
    for value in ("1994-02-09T00:00:00.000001Z", "1994-02-09T00:00:00.000001+00:00"):
        payload["cutoff"] = value
        changed = RequestBinding.model_validate_json(json.dumps(payload))
        assert changed.cutoff == typed.replace(microsecond=1)
        assert changed.digest() != original.digest()
    with pytest.raises(ValidationError):
        RequestBinding(**{**payload, "cutoff": typed.replace(tzinfo=None)})


@pytest.mark.parametrize("mode", ["score", "monitor"])
def test_saved_classification_units(mode: str) -> None:
    """A saved classifier emits scores, even when there are no outcome metrics."""
    data = json.loads(DRAFT.read_bytes())
    data.update(
        mode=mode,
        split={"strategy": "batch"},
        model={"task": "classification", "artifact_run": "fit"},
        evaluation={"primary": None, "baseline": None},
    )
    data["data"].update(target=None, positive=None, mature_at=None)
    data["data"]["fields"].pop()
    if mode == "monitor":
        data["monitoring"] = dict(
            mode="compare_windows",
            reference_run="fit",
            score_run="batch",
            reference_start="1994-02-06T00:00:00Z",
            reference_end="1994-02-07T00:00:00Z",
            observe_start="1994-02-08T00:00:00Z",
            observe_end="1994-02-09T00:00:00Z",
            as_of="1994-02-09T00:00:00Z",
            input_edges=[25, 50],
            score_edges=[0.5],
            statistic="total_variation",
            alert_above=0.2,
            recover_below=0.1,
            min_units=8,
            alert="once_per_episode",
        )
    load_contract("workflow", json.dumps(data))
    if mode == "monitor":
        window = data["monitoring"]
        for invalid in ([-2.5], [0.0], [1.0], [1.1]):
            window["score_edges"] = invalid
            with pytest.raises(ValidationError):
                load_contract("workflow", json.dumps(data))
        window["score_edges"] = [0.5]
        for field in ("reference_start", "reference_end", "observe_start", "observe_end", "as_of"):
            original = window[field]
            window[field] = original.replace("Z", ".0000009Z")
            with pytest.raises(ValidationError):
                load_contract("workflow", json.dumps(data))
            window[field] = original
    for unit in ("cluster", "kW", "USD"):
        data["output"]["unit"] = unit
        with pytest.raises(ValidationError):
            load_contract("workflow", json.dumps(data))


def test_pair_training_cutoff() -> None:
    """Reject training beyond the declared snapshot before comparing supplied scores."""
    draft = json.loads(DRAFT.read_bytes())
    draft.update(
        mode="compare",
        split={"strategy": "supplied"},
        model=dict(
            task="regression",
            candidate="a",
            reference="b",
            train_entities=["older"],
            training_end=draft["data"]["cutoff"],
        ),
    )
    data = draft["data"]
    data["positive"] = None
    fields = data["fields"]
    fields[-1].update(dtype="float", unit="USD")
    for name in ("candidate", "reference"):
        fields.append(
            {**fields[-1], "role": name, "source": name, "column": name, "available_at": "Known"}
        )
    draft["output"]["unit"] = "USD"
    draft["evaluation"].update(
        primary="mae",
        secondary=[],
        direction="minimize",
        baseline="supplied",
        weight="entity",
        min_events=0,
        uncertainty="paired_order",
        seed=7,
    )
    load_contract("workflow", json.dumps(draft))
    for end in ("1994-02-09T00:00:00.000001Z", "1994-02-09T00:00:00.0000009Z", "760752000"):
        draft["model"]["training_end"] = end
        with pytest.raises(ValidationError):
            load_contract("workflow", json.dumps(draft))


def test_calibration_requires_fit_rows() -> None:
    """A declared 900-row development block cannot all be held for calibration."""
    draft = json.loads(DRAFT.read_bytes())
    draft["calibration"] = dict(
        mode="isotonic-clip-v1", partition="development_tail", rows=200, minimum_per_class=20
    )
    draft["evaluation"].update(primary="brier", direction="minimize", secondary=["roc_auc"])
    load_contract("workflow", json.dumps(draft))
    for rows in (900, 1500, 1501):
        draft["calibration"]["rows"] = rows
        with pytest.raises(ValidationError):
            load_contract("workflow", json.dumps(draft))
