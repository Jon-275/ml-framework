"""Resolving a file cannot execute an algorithm or retain caller-owned inputs."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

DRAFT = Path(__file__).parent / "fixtures/workflow/renewal.json"


def test_c01() -> None:
    """YAML, JSON and Python agree and an edit to any nested caller value is isolated."""
    from ml_delivery.workflow_spec import resolve

    draft = json.loads(DRAFT.read_bytes())
    encoded = yaml.safe_dump(draft, sort_keys=False).encode()
    parsed = resolve(encoded)
    explicit = resolve(DRAFT.read_bytes(), kind="json")
    del draft["execution"]["threads"]
    native = resolve(draft)
    draft["data"]["fields"][0]["column"] = "other"
    returned = native.document()
    returned["mode"] = "other"
    assert parsed.canonical == native.canonical == explicit.canonical
    assert parsed.config_id == native.config_id == explicit.config_id
    assert native.document()["mode"] == "fit_and_evaluate"
    assert parsed.algorithm == "logistic-regression"
    assert dict(parsed.parameters)["max_iter"] == 300
    assert parsed.source_digest != explicit.source_digest
    assert parsed.provenance != native.provenance
    leaves = {leaf.path: leaf for leaf in native.provenance}
    assert leaves["execution.threads"].origin == "workflow/1"
    assert leaves["data.fields.0.column"].origin == "python"
    assert all(leaf.line for leaf in parsed.provenance if leaf.origin == "yaml")
    assert resolve(b"# notes\n" + encoded).config_id == native.config_id


@pytest.mark.parametrize(
    "unsafe",
    [
        "true",
        "01",
        "yes",
        "NO",
        "~",
        "True",
        "2020-01-02",
        "12:55",
        "0x10",
        "0o12",
        ".nan",
        "-.Inf",
        "1e9999",
        "1_000",
        "!!str abc",
        "&x abc",
        "*missing",
        "! abc",
        "'password=private'",
        "'${PRIVATE}'",
        "'{{PRIVATE}}'",
        "'sk-abcdefghijklmno123456789'",
        '"' + ("a" * 513) + '"',
    ],
)
def test_ambiguous(unsafe: str) -> None:
    """A valid free text position must still reject ambiguous or sensitive content."""
    from ml_delivery.workflow_spec import resolve

    data = yaml.safe_dump(json.loads(DRAFT.read_bytes())).encode()
    data = data.replace(b"Synthetic accounts", unsafe.encode())
    assert unsafe.encode() in data
    with pytest.raises(ValueError) as err:
        resolve(data)
    assert "PRIVATE" not in str(err.value)


@pytest.mark.parametrize(
    "bad",
    [
        b"schema: workflow/1\n",
        b"---\nx: y\n",
        b"<<: {}\n",
        b"1: foo\n",
        b"\xff",
        b" " * 262145,
        b"x: " + b"[" * 33 + b"]" * 33,
        b"x: [" + b"0," * 10000 + b"]",
        b"x: &a {}\ny: *a",
    ],
)
def test_syntax(bad: bytes) -> None:
    """Reject duplicates, aliases and over-budget documents before model construction."""
    from ml_delivery.workflow_spec import resolve

    with pytest.raises(ValueError):
        resolve(yaml.safe_dump(json.loads(DRAFT.read_bytes())).encode() + bad)


def test_json_and_native() -> None:
    """Reject YAML-only syntax in JSON, unknown catalog pairs and non-JSON keys."""
    from ml_delivery.workflow_spec import resolve

    with pytest.raises(ValueError):
        resolve(b"# comment\n" + DRAFT.read_bytes(), kind="json")
    with pytest.raises(ValueError):
        resolve(b'{"mode":"compare",' + DRAFT.read_bytes().strip()[1:], kind="json")
    data = json.loads(DRAFT.read_bytes())
    data["model"]["algorithm"] = "random-forest"
    with pytest.raises(ValueError):
        resolve(data)
    data["model"]["parameters"] = {"n_estimators": 100, "random_state": 42, "n_jobs": 1}
    assert dict(resolve(data).parameters)["max_depth"] == 6
    data["model"]["implementation"] = "0.1.2"
    assert resolve(data).readiness == "version_mismatch"
    data["data"]["fields"][0][123] = None
    with pytest.raises(ValueError):
        resolve(data)


def test_passive() -> None:
    """Deny every provider import in a clean interpreter during preview."""
    program = """
import sys
class Deny:
    def find_spec(self,name,*args):
        if name.split('.')[0] in ('sklearn','statsforecast','xgboost','optuna'):
            raise AssertionError(name)
sys.meta_path.insert(0,Deny())
from ml_delivery.workflow_spec import resolve
assert resolve(sys.stdin.buffer.read(), kind='json').algorithm == 'logistic-regression'
"""
    subprocess.run([sys.executable, "-I", "-c", program], input=DRAFT.read_bytes(), check=True)


def test_unicode_round_trip() -> None:
    """Canonical output must remain a valid input for text beyond the BMP."""
    from ml_delivery.workflow_spec import resolve

    data = json.loads(DRAFT.read_bytes())
    data["purpose"]["population"] = "Synthetic accounts 🌎"
    parsed = resolve(data)
    assert resolve(parsed.canonical, kind="json").canonical == parsed.canonical
    assert resolve(json.dumps(data).encode(), kind="json").config_id == parsed.config_id


def test_contract_dump_replay(tmp_path: Path) -> None:
    """A typed round trip cannot invent changes or break a previously accepted export."""
    from ml_contracts import load_contract
    from ml_delivery import Workflow
    from ml_delivery.workflow_spec import resolve

    raw = DRAFT.read_bytes()
    materialized = load_contract("workflow", raw).model_dump_json().encode()
    first = resolve(raw, kind="json")
    second = resolve(materialized, kind="json")
    assert first.config_id == second.config_id and first.canonical == second.canonical
    prior = tmp_path / "prior.json"
    prior.write_bytes(raw)
    copy = tmp_path / "copy.json"
    copy.write_bytes(materialized)
    draft = Workflow.load(str(prior), workspace="unused")
    target = str(tmp_path / "output.yaml")
    saved = draft.export(target, request_id="draft1")
    restored = Workflow.load(str(copy), workspace="unused")
    assert restored.preview(against=prior.name).details["changes"] == []
    assert restored.export(target, request_id="draft1") == saved
