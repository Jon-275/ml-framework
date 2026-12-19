"""Check paired simulation identity using an external hand-written scenario."""

import json
import traceback
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from ml_contracts import (
    SimulationInputs,
    canonical_digest,
    load_contract,
    match_simulation_inputs,
    schema_document,
)
from ml_contracts.cli import main

FILE = Path(__file__).resolve().parents[3] / "tests/fixtures/simulation.json"
RAW = FILE.read_text()
PIN = "b8155b17117b15e82d5e8d9598a975e52077b9a9d4759c97d8250b9bc9c3b599"


def parse(data: dict[str, Any]) -> SimulationInputs:
    result = load_contract("simulation", json.dumps(data))
    assert isinstance(result, SimulationInputs)
    return result


def match(a: SimulationInputs, b: SimulationInputs) -> SimulationInputs:
    return match_simulation_inputs(
        a, b, reference_policy="fixed", candidate_policy="indexed", expected_digest=PIN
    )


def test_readback_after_failures(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    record = json.loads(RAW)
    Draft202012Validator(json.loads(schema_document("simulation"))).validate(record)
    assert record["assumptions_digest"] == canonical_digest({"base_rate_bp": 250})
    original = parse(record)
    record["paths"].reverse()
    reordered = parse(record)
    assert original == reordered
    assert reordered.digest() == PIN
    assert len(original.paths) == 2 and sum(len(p.inputs) for p in original.paths) == 6
    path = tmp_path / "private_marker.json"
    for payload in (
        RAW,
        RAW[:34],
        None,
        RAW.replace('"period": 2', '"private_marker": 5'),
        RAW.replace('"seed": 17', '"seed": "private_marker"'),
        RAW,
    ):
        if payload is None:
            path.unlink()
        else:
            path.write_text(payload)
        status = main(["validate", "simulation", str(path)])
        out, err = capsys.readouterr()
        if payload == RAW:
            assert status == 0 and not err
            assert json.loads(out) == {"valid": True, "kind": "simulation", "digest": PIN}
        else:
            assert status == 1 and not out
            assert not json.loads(err)["valid"]
            assert all(token not in err for token in ("digest", "private_marker", "Traceback"))
    restored = load_contract("simulation", original.model_dump_json())
    assert isinstance(restored, SimulationInputs)
    assert match(restored, reordered) == match(reordered, original) == original
    assert path.read_text() == RAW


@pytest.mark.parametrize(
    ("field", "new"),
    [
        ("generator_id", "other"),
        ("generator_version", "2"),
        ("seed", 18),
        ("assumptions_revision", "r2"),
        ("assumptions_digest", "e" * 64),
        ("unit", "points"),
        ("ticks_per_unit", 100),
        ("period_unit", "month"),
        ("value", 11),
        ("path_id", "c"),
        ("swap", None),
        ("both_short", None),
        ("both_missing", None),
    ],
)
def test_compare_to_external_pin(field: str, new: Any) -> None:
    data = json.loads(RAW)
    original = parse(data)
    paths = data["paths"]
    if field == "value":
        paths[0]["inputs"][0]["value"] = new
    elif field == "path_id":
        paths[0]["path_id"] = new
    elif field == "swap":
        paths[0]["inputs"], paths[1]["inputs"] = paths[1]["inputs"], paths[0]["inputs"]
    elif field == "both_short":
        data["grid"].pop()
        for row in paths:
            row["inputs"].pop()
    elif field == "both_missing":
        paths.pop()
    else:
        data[field] = new
    changed = parse(data)
    assert original.digest() != changed.digest()
    for a, b in ((original, changed), (changed, original), (changed, changed)):
        with pytest.raises(ValueError, match="frozen"):
            match(a, b)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("source", None),
        ("source", "observed"),
        ("schema_version", "1.0.0"),
        ("sampling_unit", "year"),
        ("seed", False),
        ("seed", -1),
        ("seed", 2**64),
        ("ticks_per_unit", 0),
        ("unit", ""),
        ("paths", []),
        ("grid", []),
        ("grid", [1, 3]),
        ("grid", [1, 1, 2]),
        ("grid", [2, 1, 3]),
        ("period", 2),
        ("period", True),
        ("value", True),
        ("value", 1.0),
        ("value", None),
        ("value", 2**63),
        ("path_id", "b"),
        ("actual", "private_marker"),
        ("missing", None),
        ("extra", None),
        ("reorder", None),
    ],
)
def test_invalid_scenarios(field: str, value: Any) -> None:
    data = json.loads(RAW)
    path = data["paths"][0]
    cells = path["inputs"]
    if field == "source" and value is None:
        del data[field]
    elif field in {"value", "period", "actual"}:
        cells[0][field] = value
    elif field == "path_id":
        path[field] = value
    elif field == "missing":
        cells.pop(1)
    elif field == "extra":
        cells.append({"period": 4, "value": 2})
    elif field == "reorder":
        cells.reverse()
    else:
        data[field] = value
    with pytest.raises(ValueError) as exc:
        parse(data)
    assert "private_marker" not in "".join(traceback.format_exception(exc.value))


def test_no_bypass_from_copies_or_duplicate_keys() -> None:
    original = parse(json.loads(RAW))
    for payload in (
        RAW.replace('"seed": 17', '"seed": 17,"seed": 17'),
        RAW.replace('"source": "simulated"', '"source": "observed","source": "simulated"'),
        RAW.replace('"value": 3', '"value": 12,"value": 3'),
        RAW.replace('"value": 3', '"value": NaN'),
    ):
        with pytest.raises(ValueError):
            load_contract("simulation", payload)
    first, other = original.paths
    corrupted = first.model_copy(update={"inputs": first.inputs[:-1]})
    with pytest.raises(ValueError):
        match(original, original.model_copy(update={"paths": (corrupted, other)}))
    for left, right in (("fixed", "fixed"), ("", "indexed"), ("fixed", "bad id")):
        with pytest.raises(ValueError):
            match_simulation_inputs(
                original,
                original,
                reference_policy=left,
                candidate_policy=right,
                expected_digest=PIN,
            )


def test_integer_boundaries_and_uniform_gaps() -> None:
    data = json.loads(RAW)
    data["seed"] = 2**64 - 1
    data["paths"][0]["inputs"][0]["value"] = -(2**63)
    data["paths"][1]["inputs"][0]["value"] = 2**63 - 1
    large = parse(data)
    assert large.paths[1].inputs[0].value == 2**63 - 1
    assert load_contract("simulation", large.model_dump_json()) == large
    data["grid"].pop(1)
    for row in data["paths"]:
        row["inputs"].pop(1)
    with pytest.raises(ValueError):
        parse(data)


def test_revalidate_reference_and_candidate_before_pairing() -> None:
    source = parse(json.loads(RAW))
    for corrupted in (
        source.model_copy(update={"actual": True}),
        source.model_copy(update={"seed": True}),
        source.model_copy(update={"source": "observed"}),
    ):
        with pytest.raises(ValueError):
            match(corrupted, source)
        with pytest.raises(ValueError):
            match(source, corrupted)
    assert match(source, source).digest() == PIN


def test_unreadable_packaged_schema(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unreadable(name: str) -> str:
        raise PermissionError("private_marker")

    monkeypatch.setattr("ml_contracts.cli.schema_document", unreadable)
    assert main(["schema", "simulation"]) == 1
    out, err = capsys.readouterr()
    assert not out and "private_marker" not in err
    assert "packaged simulation schema" in json.loads(err)["error"]
