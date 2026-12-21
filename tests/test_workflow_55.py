"""Add a descriptive error diagnostic independently of the review rule."""

import json
from pathlib import Path

import pytest
from ml_contracts.analysis import AnalysisRecord


def test_ext_diag() -> None:
    """Count only strict exceedances, preserving the original recorded verdict."""
    from ml_framework.diagnostics import tail_rate

    path = Path(__file__).parent / "fixtures/workflow/expenses-analysis.json"
    record = AnalysisRecord.model_validate_json(path.read_bytes())
    original = record.canonical()
    result = tail_rate((1, 3, 5), threshold=3)
    assert (result.above, result.rows, result.rate) == (1, 3, 1 / 3)
    assert tail_rate((-5, -3, 1), 3) == result
    empty = tail_rate((), 3)
    assert empty.rate is None and empty.reason == "empty_panel"
    assert tail_rate((0, 0), 0).rate == 0
    assert (
        record.canonical() == original
        and record.decision.verdict == json.loads(original)["decision"]["verdict"]
    )
    for invalid in (float("inf"), float("nan")):
        with pytest.raises(ValueError):
            tail_rate((1, invalid), 3)
        with pytest.raises(ValueError):
            tail_rate((1,), invalid)
    with pytest.raises(ValueError):
        tail_rate((1,), -1)
