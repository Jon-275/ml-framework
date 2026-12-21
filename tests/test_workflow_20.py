"""Closed evidence before any rendering, including unavailable ranking."""

import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from ml_contracts import load_contract, schema_document


def analysis() -> dict[str, Any]:
    """Build a complete tiny comparison with a genuine zero and unavailable inference."""
    metric = dict(
        id="roc_auc",
        scope="Validation",
        source="panel",
        status="available",
        reason="Paired result",
        unit="unitless",
        direction="maximize",
        candidate=0,
        baseline=0.5,
        gain=-0.5,
        minimum_gain=0.02,
        support=dict(rows=2, units=2, events=1, series=None, groups=None),
        uncertainty=dict(
            method="Unavailable",
            level=None,
            lower=None,
            upper=None,
            seed=None,
            resample="No resampling",
            attempted=0,
            usable=0,
            omitted=0,
        ),
    )
    return dict(
        schema_version="analysis.v1",
        run_id="r1",
        analysis_id="a1",
        task="classification",
        mode="compare",
        run_status="committed",
        decision=dict(
            question="Does ranking improve?",
            verdict="blocked",
            summary="Hold.",
            owner="Reviewer",
            action="Collect outcomes.",
            blockers=["Low support"],
            limitations="Synthetic only",
            criteria="Ten units",
        ),
        data=dict(
            design="Paired rows",
            source=2,
            rejected=0,
            excluded=0,
            train=0,
            validation=2,
            audit=0,
            purged=0,
            score=0,
            delivered=2,
        ),
        metrics=[metric],
        diagnostics=["Two validation rows"],
        modules={f"C{i:02}": dict(status="available", detail="panel") for i in range(1, 13)},
        reproduction=dict(
            config="a" * 64,
            input="b" * 64,
            model="supplied",
            runtime="private",
            usage="Synthetic review",
            inventory=["analysis.json"],
        ),
    )


def test_analysis() -> None:
    """Round-trip through the public loader and schema. Keep zero distinct from null."""
    from ml_contracts.analysis import AnalysisRecord

    original = analysis()
    validator = Draft202012Validator(json.loads(schema_document("analysis")))
    validator.validate(original)
    record = load_contract("analysis", json.dumps(original))
    assert isinstance(record, AnalysisRecord)
    assert record.metrics[0].candidate == 0
    sealed = record.canonical()
    original["metrics"][0].update(
        status="undefined", reason="Only one class", candidate=None, baseline=None, gain=None
    )
    original["metrics"][0]["support"]["events"] = 0
    missing = AnalysisRecord.model_validate_json(json.dumps(original))
    assert missing.metrics[0].candidate is None and missing.digest() != record.digest()
    assert record.canonical() == sealed and load_contract("analysis", sealed) == record
    validator.validate(json.loads(missing.canonical()))
    with pytest.raises(ValueError):
        load_contract("analysis", sealed.replace(b'"C01":', b'"C01":{}, "C01":'))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("direction", "minimize"),
        ("id", "auc"),
        ("reason", "invented"),
        ("candidate", 1.01),
        ("candidate", None),
        ("gain", 0.5),
        ("status", "missing"),
        ("support.units", 3),
        ("uncertainty.usable", 1),
        ("uncertainty.level", 1.1),
    ],
)
def test_inconsistent_metric(field: str, value: object) -> None:
    """Reject unsupported reasons, false gains and impossible evidence."""
    data = analysis()
    obj = data["metrics"][0]
    parts = field.split(".")
    if len(parts) == 2:
        obj = obj[parts[0]]
    obj[parts[-1]] = value
    with pytest.raises(ValueError):
        load_contract("analysis", json.dumps(data))


def test_partial() -> None:
    """Every module, blocker and disposition counts."""
    for section, changes in [
        ("modules", {"C13": {}}),
        ("data", {"source": 3}),
        ("decision", {"blockers": []}),
        ("decision", {"verdict": "eligible_for_review"}),
    ]:
        data = analysis()
        data[section].update(changes)
        with pytest.raises(ValueError):
            load_contract("analysis", json.dumps(data))
    data = analysis()
    del data["modules"]["C12"]
    with pytest.raises(ValueError):
        load_contract("analysis", json.dumps(data))


@pytest.mark.parametrize("name", ["renewal", "expenses"])
def test_examples(name: str) -> None:
    """Read historical synthetic design illustrations without changing their claims."""
    path = Path(__file__).parent / "fixtures/workflow" / f"{name}-analysis.json"
    value = load_contract("analysis", path.read_bytes())
    assert value.model_dump(mode="json") == json.loads(path.read_bytes())
