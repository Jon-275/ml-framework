"""A report must visibly separate historical evidence from simulated actions."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from ml_delivery.assessment import evaluate, example, freeze
from ml_delivery.brief import audit_brief, demand_assessment, demand_evidence, portfolio
from ml_delivery.demand_pilot import run_pilot
from ml_delivery.staging import Rehearsal


def test_report(tmp_path: Path) -> None:
    plan, panel = example()
    item = evaluate(tmp_path, freeze(tmp_path, plan), panel)
    text = audit_brief(tmp_path, item.digest())
    assert text == audit_brief(tmp_path, item.digest())
    assert "6 independent" in text and item.panel_digest in text
    assert "not approved" in text.lower()
    with pytest.raises(FileNotFoundError):
        audit_brief(tmp_path, item.digest(), "0" * 64)


def test_demand_review(tmp_path: Path) -> None:
    pilot = run_pilot()
    result = demand_assessment(pilot)
    assert result.units == len(pilot.meters)
    assert result.rows == len(pilot.rows)
    assert result.candidate_loss == pytest.approx(
        sum(m.candidate_mae_kw for m in pilot.meters) / result.units
    )
    assert "synthetic" in portfolio([pilot])
    expires = datetime.now(UTC) + timedelta(hours=1)
    with pytest.raises(ValueError):
        demand_evidence(pilot.model_copy(update={"panel_digest": "0" * 64}), expires)
    evidence, rows = demand_evidence(pilot, expires)
    assert evidence.assessment_digest == result.digest()
    trial = Rehearsal(
        tmp_path,
        tenant="district",
        target="forecast",
        reviewer="review",
        operator="ops",
        resolve=lambda _: evidence,
    )
    if not evidence.eligible:
        with pytest.raises(ValueError):
            trial.stage(evidence, rows, "first")
    else:
        trial.stage(evidence, rows, "first")
        trial.stage(evidence, rows, "repeat")
        assert trial.candidate(evidence.run_id).evidence == evidence
