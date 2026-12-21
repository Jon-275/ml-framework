"""Retain sanitized, attempt-bound search evidence on a genuine isolated failure."""

import csv
import json
from pathlib import Path

import pytest
from ml_delivery import Workflow
from ml_delivery.intake_example import init_decision
from ml_delivery.workflow_execution import _ports, current
from tests.test_workflow_30 import DRAFT


def test_failure_retention(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make only the first inner training partition single-class."""
    init_decision(tmp_path / "demo", rows=1500)
    monkeypatch.chdir(tmp_path / "demo")
    spec = json.loads(DRAFT.read_bytes())
    spec["tuning"] = dict(
        mode="grid",
        space={"C": [0.1, 1.0, 10.0]},
        folds=3,
        strategy="forward",
        objective="roc_auc",
        aggregation="equal_fold_mean",
        blocks="equal_expanding",
        seed=42,
        trials=3,
        timeout_seconds=90,
        tie="first_declared",
        stop="complete_or_block",
    )
    data = Path("example.csv")
    rows = list(csv.reader(data.read_text().splitlines()))
    for row in rows[1:226]:
        row[4] = "0"
    with data.open("w", newline="") as stream:
        csv.writer(stream).writerows(rows)
    workspace = Path("work").absolute()
    w = Workflow.from_draft(spec, workspace=str(workspace))
    with pytest.raises(ValueError):
        w.run(request_id="grid")
    claim = current(workspace, request_id="grid")
    assert claim.state == "failed" and claim.inventory is None and claim.failure_digest
    evidence = _ports(workspace, claim.binding.workspace).read(
        "inventory.json", claim.failure_digest
    )
    record = json.loads(evidence)
    assert record["attempt"] == claim.attempt_id and record["binding"] == claim.binding.digest()
    assert record["search"]["attempts"][-1]["status"] == "failed"
    assert b"Account" not in evidence and b"winner" not in evidence
