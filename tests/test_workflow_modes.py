"""Exercise the same execution service across the task-specific data functions."""

from pathlib import Path

import pytest
from ml_delivery import Workflow
from tests.test_workflow_40 import observations, profile


def test_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep regression identity, support and reviewer wording through report replay."""
    monkeypatch.chdir(tmp_path)
    spec = profile("regression")
    Path(spec.data.source).write_bytes(observations())
    w = Workflow.from_draft(spec.model_dump(mode="json"), workspace="work")
    run = w.run(request_id="cost").require_success()
    assert run.decision and "training median" in run.decision["criteria"]
    assert "site" in run.decision["limitations"]
    assert run.details["split_counts"]["validation"] == 300
    assert w.run(request_id="cost").analysis_id == run.analysis_id
