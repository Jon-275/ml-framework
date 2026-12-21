"""Rehearse two skills across four local layouts with a recording broker, without AI."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from tests.test_workflow_15 import snapshot
from tests.test_workflow_16 import DRAFT, Recorder, request


@pytest.mark.parametrize("client", ["codex", "claude", "app", "agy"])
def test_s01(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, client: str) -> None:
    """Upgrade, design, check and return to the exact prior ownership inventory."""
    from ml_delivery import skill_distribution as dist
    from ml_delivery.agent_adapter import dispatch
    from ml_delivery.intake_example import init_decision
    from ml_delivery.workflow_spec import resolve

    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "project"
    init_decision(root, rows=1500)
    previous = dist.plan(root, [client], version="0.1.0")
    dist.apply(root, previous["plan_id"])
    original = snapshot(root)
    next_plan = dist.plan(root, [client], version="0.2.0")
    dist.apply(root, next_plan["plan_id"])
    assert dist.verify(root)["qualified"] is False
    names = root / dist.HOSTS[client]
    for skill, question in (
        ("ml-design", "What counts as renewal"),
        ("ml-check-data", "Which source version"),
    ):
        text = (names / skill / "SKILL.md").read_text()
        assert question in text and "references/contract.md" in text
        assert "restricted" in text and "Stop" in text
    before = snapshot(root)
    for missing in (
        {"skill": "ml-design", "operation": "draft"},
        {"skill": "ml-check-data", "operation": "check-data"},
    ):
        raw = json.dumps(missing).encode()
        denied = Recorder(root, raw)
        assert dispatch(raw, broker=denied)["kind"] == "error"
        assert denied.calls == []
    assert before == snapshot(root)
    raw = request("draft", template="renewal", output="model.yaml", request_id="design1")
    saved = dispatch(raw, broker=Recorder(root, raw))
    assert saved["request_id"] == "design1"
    assert saved["config_id"] == resolve(DRAFT.read_bytes()).config_id
    doc = json.loads(DRAFT.read_bytes())
    doc["model"]["parameters"]["max_iter"] = 400
    (root / "edited.json").write_text(json.dumps(doc))
    raw = request("preview", path="edited.json", against="model.yaml")
    broker = Recorder(root, raw)
    broker.grant = replace(broker.grant, config_id=resolve(doc).config_id)
    changes = dispatch(raw, broker=broker)["details"]["changes"]
    assert changes == [
        {"path": "model.parameters.max_iter", "old": 300, "new": 400, "impact": "training"}
    ]
    before_check = snapshot(root)
    raw = request("check-data", path="model.yaml")
    broker = Recorder(root, raw)
    broker.approve_source("example.csv")
    check = dispatch(raw, broker=broker)
    assert check["data_valid"] and check["details"]["accepted"] == 1500
    assert check["details"]["rejected"] == 0 and len(broker.calls) == 1
    assert snapshot(root) == before_check
    restore = dist.plan(root, [client], version="0.1.0")
    dist.apply(root, restore["plan_id"])
    assert dist.verify(root)["version"] == "0.1.0"
    assert all(snapshot(root)[key] == value for key, value in original.items())


@pytest.mark.parametrize("client", ["codex", "claude", "app", "agy"])
def test_s02(client: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """On every layout report both ambiguous rows and one independent late feature."""
    from ml_delivery import skill_distribution as dist
    from ml_delivery.agent_adapter import dispatch
    from ml_delivery.intake_example import init_decision
    from ml_delivery.workflow_spec import resolve

    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / client
    init_decision(root)
    dist.apply(root, dist.plan(root, [client])["plan_id"])
    doc = json.loads(DRAFT.read_bytes())
    mapping = json.loads((root / "fields.json").read_bytes())
    doc["data"].update(
        source="errors.csv",
        cutoff=mapping["cutoff"],
        expected_rows=10,
        totals=[{"column": "usage", "expected": mapping["controls"][0]["expected"]}],
    )
    (root / "errors.yaml").write_text(json.dumps(doc))
    raw = request("check-data", path="errors.yaml")
    broker = Recorder(root, raw)
    broker.grant = replace(broker.grant, config_id=resolve(doc).config_id)
    broker.approve_source("errors.csv")
    before = snapshot(root)
    summary = dispatch(raw, broker=broker)
    assert not summary["data_valid"] and summary["state"] == "succeeded"
    assert summary["details"]["rejected"] == 3 and summary["details"]["accepted"] == 7
    assert summary["details"]["exclusions"] == {"duplicate_key": 2, "late_feature": 1}
    assert snapshot(root) == before


def test_calibration_partition() -> None:
    """Expose legitimate purges, reject missing or contradictory disposition counts."""
    from ml_delivery.agent_adapter import _inspection
    from ml_delivery.workflow_spec import resolve

    draft = json.loads(DRAFT.read_bytes())
    draft["calibration"] = {
        "mode": "isotonic-clip-v1",
        "partition": "development_tail",
        "rows": 200,
        "minimum_per_class": 10,
    }
    draft["evaluation"].update(primary="brier", secondary=["roc_auc"], direction="minimize")
    spec = resolve(draft)
    fields = [
        {"field": f"data.fields[{i}]", "role": f.role, "type": f.dtype}
        for i, f in enumerate(spec.spec().data.fields)
    ]
    summary: dict[str, object] = dict(
        total=1500,
        accepted=1500,
        rejected=0,
        excluded=0,
        field_mappings=fields,
        exclusions={},
        issues=[],
        omitted_issues=0,
        training_profile=None,
        split_counts=dict(train=699, calibration=200, validation=300, audit=300, purged=1),
        reconciliation=dict(
            ordinal_coverage=True,
            expected_rows=1500,
            count_matches=True,
            controls=1,
            totals_match=True,
            purges={"train_label_too_late": 1},
        ),
    )
    assert _inspection(summary, True, spec)["split_counts"]["calibration"] == 200
    check = summary["reconciliation"]
    assert isinstance(check, dict)
    check["purges"] = {"train_label_too_late": 2}
    with pytest.raises(ValueError):
        _inspection(summary, True, spec)
    check["purges"] = {
        "train_label_too_late": 1,
        "calibration_label_too_late": 1,
        "validation_label_too_late": 1,
    }
    summary["split_counts"] = dict(train=699, calibration=199, validation=299, audit=300, purged=3)
    assert _inspection(summary, True, spec)["split_counts"]["calibration"] == 199
    check["purges"] = {"train_label_too_late": 2, "validation_label_too_late": 1}
    with pytest.raises(ValueError):
        _inspection(summary, True, spec)
    check["purges"] = {"calibration_label_too_late": 200}
    summary["split_counts"] = dict(train=700, calibration=0, validation=300, audit=300, purged=200)
    with pytest.raises(ValueError):
        _inspection(summary, True, spec)
    check.pop("purges")
    for name in ("train", "validation", "audit"):
        counts = dict(train=700, calibration=200, validation=300, audit=300, purged=0)
        counts["train" if name != "train" else "audit"] += counts[name]
        counts[name] = 0
        summary["split_counts"] = counts
        with pytest.raises(ValueError):
            _inspection(summary, True, spec)


@pytest.mark.parametrize("case", ["calibrated", "mixed", "unavailable", "no_controls"])
def test_bound_coverage(tmp_path: Path, case: str) -> None:
    """Validate real private receipts with calibration, grouped issues and coverage limits."""
    import csv

    from ml_delivery import Workflow
    from ml_delivery.agent_adapter import dispatch
    from ml_delivery.intake_example import init_decision

    root = tmp_path / "case"
    init_decision(root, rows=1500)
    source = root / "example.csv"
    doc = json.loads(DRAFT.read_bytes())
    if case == "calibrated":
        doc["calibration"] = {
            "mode": "isotonic-clip-v1",
            "partition": "development_tail",
            "rows": 200,
            "minimum_per_class": 10,
        }
        doc["evaluation"].update(primary="brier", secondary=["roc_auc"], direction="minimize")
        doc["split"]["gap_hours"] = 1
    elif case == "mixed":
        rows = list(csv.reader(source.read_text().splitlines()))
        rows[1][1], rows[2][2] = "bad date", "bad integer"
        with source.open("w", newline="") as stream:
            csv.writer(stream).writerows(rows)
    elif case == "unavailable":
        source.write_bytes(b"")
    else:
        doc["data"]["totals"] = []
    path = root / "design.json"
    path.write_text(json.dumps(doc))
    expected = Workflow.load(str(path), workspace="unused").check_data()
    raw = request("check-data", path=path.name)
    broker = Recorder(root, raw)
    broker.grant = replace(broker.grant, config_id=expected.config_id)
    broker.approve_source(source.name)
    result = dispatch(raw, broker=broker)
    assert result["data_valid"] is expected.data_valid
    assert result["limitations"] == list(expected.limitations)
    public = result["details"]
    assert all(value == expected.details[key] for key, value in public.items())
    assert "source_digest" not in public and "training_profile" not in public
    if case == "calibrated":
        assert public["split_counts"] == dict(
            train=699, calibration=199, validation=299, audit=300, purged=3
        )
    elif case == "mixed":
        assert public["exclusions"] == {"invalid_value": 2, "total_mismatch": 1}
        assert len(expected.details["issues"]) == 3
    elif case == "unavailable":
        assert "UNAVAILABLE_ROW_COVERAGE" in result["limitations"]
    else:
        assert "ROW_COUNT_ONLY" in result["limitations"]
    wrong = expected.to_dict()
    wrong["limitations"] = [] if expected.limitations else ["TRAINING_COVERAGE_WITHHELD"]
    broker.reply = json.dumps(wrong).encode()
    assert dispatch(raw, broker=broker)["code"] == "INVALID_RESPONSE"
