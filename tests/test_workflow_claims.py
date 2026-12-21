"""Fail closed when a pinned producer contradicts its own review evidence."""

import json
from pathlib import Path
from typing import Any

import pytest
from ml_contracts.analysis import AnalysisRecord
from ml_reporting.cli import main
from scripts import check_reporting
from tests.test_workflow_28 import sample


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("metrics.0.uncertainty.lower", -0.1),
        ("metrics.0.uncertainty.lower", 0.019999999),
        ("metrics.0.uncertainty.lower", None),
        ("metrics.0.uncertainty.lower", 0.45),
        ("metrics.0.minimum_gain", 0.35),
        ("metrics.0.minimum_gain", None),
        ("metrics.0.support.rows", 9999),
        ("metrics.0.support.rows", 299),
        ("metrics.0.support.events", 0),
        ("task", "regression"),
        ("decision.verdict", "retain_baseline"),
    ],
)
def test_pinned_claim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    key: str,
    value: object,
) -> None:
    """Even valid independent receipt and grant pins cannot authorize false claims."""
    data = sample("renewal").model_dump(mode="json")
    obj: Any = data
    for field in key.split(".")[:-1]:
        obj = obj[int(field)] if field.isdigit() else obj[field]
    obj[key.split(".")[-1]] = value
    path = tmp_path / "producer.json"
    path.write_text(json.dumps(data))
    monkeypatch.setattr(check_reporting, "FIXTURE", path)
    env, args = check_reporting.provision(tmp_path)
    for name, item in env.items():
        monkeypatch.setenv(name, item)
    assert main(args) == 2
    assert json.loads(capsys.readouterr().err)["code"] == "REPORT_UNAVAILABLE"
    assert not list((tmp_path / "workflow-data/presentations").iterdir())
    with pytest.raises(ValueError):
        AnalysisRecord.model_validate_json(path.read_bytes())


def test_unsafe_copy() -> None:
    """Recheck even a frozen model copied without validating its update."""
    data = sample("renewal")
    metric = data.metrics[0]
    altered = metric.model_copy(update={"minimum_gain": 0.5})
    with pytest.raises(ValueError):
        data.model_copy(update={"metrics": (altered,)}).canonical()


def test_slim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The approved decision carries its actual support blocker and limitation."""
    path = tmp_path / "producer.json"
    path.write_bytes(sample("expenses").canonical())
    monkeypatch.setattr(check_reporting, "FIXTURE", path)
    env, args = check_reporting.provision(tmp_path)
    for name, item in env.items():
        monkeypatch.setenv(name, item)
    args.remove("--json")
    assert main(args) == 0
    text = capsys.readouterr().out
    original = sample("expenses")
    assert original.decision.blockers[0] in text
    assert original.decision.limitations in text
    assert original.reproduction.usage in text


def test_descriptive_pair() -> None:
    """A descriptive comparison has no confidence claim or automatic recommendation."""
    data = sample("expenses").model_dump(mode="json")
    data["decision"].update(verdict="unavailable", blockers=[])
    metric = data["metrics"][0]
    metric["reason"] = "Descriptive only"
    metric["uncertainty"].update(
        method="Descriptive only",
        level=None,
        seed=None,
        attempted=None,
        usable=None,
        omitted=None,
        lower=None,
        resample="None",
    )
    record = AnalysisRecord.model_validate_json(json.dumps(data))
    assert record.metrics[0].gain == 3.0
    data["decision"]["verdict"] = "eligible_for_review"
    with pytest.raises(ValueError):
        AnalysisRecord.model_validate_json(json.dumps(data))
