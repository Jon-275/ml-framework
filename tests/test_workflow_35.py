"""Private host rehearsals must bind exact mode, input, authorization and disclosure."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from ml_delivery import Workflow
from ml_delivery import skill_distribution as dist
from ml_delivery.agent_adapter import dispatch
from ml_delivery.intake_example import init_decision
from ml_delivery.workflow_spec import resolve
from tests.test_workflow_16 import Recorder
from tests.test_workflow_32 import _batch
from tests.test_workflow_33 import CASE, data


def request(
    root: Path, config: Path, skill: str, operation: str, **fields: object
) -> dict[str, Any]:
    """Grant the exact test request and the checked source for a single write."""
    design = resolve(config.read_bytes(), kind="json")
    raw = json.dumps(dict(skill=skill, operation=operation, **fields)).encode()
    broker = Recorder(root, raw)
    broker.grant = replace(broker.grant, config_id=design.config_id)
    if operation == "run":
        broker.approve_source(design.spec().data.source)
    return dispatch(raw, broker=broker)


@pytest.mark.parametrize("host", ["codex", "claude", "app", "agy"])
def test_layout(tmp_path: Path, host: str) -> None:
    """Upgrade and downgrade exactly the three enabled resources in a disposable root."""
    root = tmp_path / "project"
    root.mkdir(mode=0o700)
    for v in ("0.3.0", "0.4.0", "0.3.0"):
        dist.apply(root, dist.plan(root, [host], version=v)["plan_id"])
        for skill in ("ml-score", "ml-compare", "ml-analyze"):
            text = (root / dist.HOSTS[host] / skill / "SKILL.md").read_text()
            assert ("restricted" in text) == (v == "0.4.0")


def test_s04(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No training authorization via scoring. A blocked comparison retains its blockers."""
    root = tmp_path / "project"
    init_decision(root, rows=1500)
    monkeypatch.chdir(root)
    design = Workflow.draft(template="renewal", workspace="unused")
    done = design.run(request_id="train").require_success()
    spec, rows = _batch()
    score = spec.model_dump(mode="json")
    score["model"]["artifact_run"] = done.run_id
    Path("batch.csv").write_bytes(rows)
    batch = root / "score.json"
    batch.write_text(json.dumps(score))
    pair = root / "pair.json"
    pair.write_bytes(CASE.read_bytes())
    Path("expenses.csv").write_bytes(data())
    refused = request(root, pair, "ml-score", "run", path="pair.json", request_id="wrong")
    assert refused["code"] == "UNSUPPORTED_OPERATION"
    scored = request(root, batch, "ml-score", "run", path="score.json", request_id="batch")
    assert scored["details"]["split_counts"]["score"] == 8
    assert scored["decision"]["verdict"] == "unavailable"
    measured = request(root, pair, "ml-compare", "run", path="pair.json", request_id="expense")
    assert measured["decision"]["verdict"] == "blocked" and measured["decision"]["blockers"]
    read = request(root, pair, "ml-analyze", "inspect", run_id=measured["run_id"])
    assert read["decision"] == measured["decision"]
    assert read["details"]["metrics"][0]["gain"] == 3
    assert read["details"]["metrics"][0]["support"]["units"] == 6
    assert "unit0" not in json.dumps(read)
    denied = request(root, pair, "ml-analyze", "run", path="pair.json", request_id="no")
    assert denied["code"] == "UNSUPPORTED_OPERATION"
