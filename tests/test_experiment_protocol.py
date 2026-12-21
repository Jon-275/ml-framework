"""Keep predictive evidence separate from intervention claims."""

from fractions import Fraction
from pathlib import Path

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from ml_framework import assessment
from pydantic import ValidationError

GUIDE = Path(__file__).resolve().parents[1] / "engineering/roadmap/experiments.md"
PREDICTIVE_FIELDS = {
    "schema_version",
    "plan_digest",
    "panel_digest",
    "metric",
    "unit",
    "rows",
    "units",
    "groups",
    "candidate_loss",
    "reference_loss",
    "gain",
    "lower_95",
    "blockers",
}


def test_predictive_lift_reconciles_without_an_effect_claim() -> None:
    plan, rows = assessment.example()
    result = assessment.compare(plan, rows)
    assert len(rows) == result.rows == 12
    assert len({m.entity for m in plan.population}) == result.units == 6
    assert result.metric == "brier" and not result.blockers and result.lower_95 > 0
    for row in rows:
        assert row.reference == 0.5
        assert row.candidate == (0.85 if row.actual else 0.15)
    baseline, candidate = Fraction(1, 2) ** 2, Fraction(15, 100) ** 2
    scores = [float(baseline), float(candidate), float(baseline - candidate)]
    assert [result.reference_loss, result.candidate_loss, result.gain] == pytest.approx(
        scores, abs=1e-12, rel=0
    )
    table = [line for line in GUIDE.read_text().splitlines() if line.startswith("| 12 |")]
    assert table == ["| 12 | 6 | " + " | ".join(map(str, scores)) + " | Withheld |"]
    for entry in ("README.md", "inference.md"):
        assert "](experiments.md)" in GUIDE.with_name(entry).read_text()


@given(st.lists(st.sampled_from(["reverse", "revise", "restore", "inject"]), max_size=10))
@example(["inject", "revise", "reverse"])
@example(["revise", "restore", "reverse"])
@settings(deadline=None, max_examples=25)
def test_replay_never_turns_prediction_into_assignment(steps: list[str]) -> None:
    plan, original = assessment.example()
    receipt = assessment.compare(plan, original)
    rows = original
    for step in steps:
        if step == "reverse":
            rows = rows[::-1]
        elif step == "revise":
            rows = tuple(r.model_copy(update={"candidate": r.reference}) for r in rows)
        elif step == "restore":
            rows = original
        else:
            payload = receipt.model_dump()
            payload["treatment_effect"] = receipt.gain
            with pytest.raises(ValidationError, match="extra_forbidden"):
                assessment.Assessment.model_validate(payload)
    result = assessment.compare(plan, rows)
    if any(r.candidate == r.reference for r in rows):
        assert result.gain == 0 and "gain not established" in result.blockers
        with pytest.raises(ValueError, match="digest mismatch"):
            assessment.inspect_report(plan, rows, receipt.digest())
    else:
        assert result == receipt
    replay = assessment.inspect_report(plan, rows, result.digest())
    assert set(result.model_dump(mode="json")) == set(replay.model_dump()) == PREDICTIVE_FIELDS
