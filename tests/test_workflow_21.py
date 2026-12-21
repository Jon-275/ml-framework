"""Reconcile temporal and unseen-entity membership before learning."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from ml_contracts.workflow import WorkflowSpec
from ml_delivery.workflow_expansion import expand
from ml_framework.data import keys


def test_c03() -> None:
    """A three-day target purges two daily observations at each boundary."""
    from ml_framework.data import partition

    path = Path(__file__).parent / "fixtures/workflow/renewal.json"
    spec = expand(WorkflowSpec.model_validate_json(path.read_bytes())).mapping.dataset
    start = datetime(2020, 1, 1, tzinfo=UTC)
    rows = pd.DataFrame(
        {
            "account_id": [str(100 - i) for i in range(100)],
            "observed_at": [start + timedelta(days=i) for i in range(100)],
            "usage": range(100),
        }
    )
    labels = {k: (i + 2, start + timedelta(days=i + 3)) for i, k in enumerate(keys(rows, spec))}
    roster = partition(rows.iloc[::-1], spec, labels)
    assert roster.counts == {"train": 58, "validation": 18, "audit": 20, "purged": 4}
    assert set(roster.purges) == {60, 61, 80, 81}
    assert roster.digest == partition(rows, spec, labels).digest
    assert [m.key for m in roster.members if m.stage == "validation"] == keys(rows, spec)[60:78]
    assert partition(rows, spec, labels, gap_hours=1).counts["train"] == 57
    with pytest.raises(ValueError, match="support"):
        partition(rows, spec, labels, gap_hours=480)
    with pytest.raises(ValueError, match="coverage"):
        partition(rows, spec, dict(list(labels.items())[1:]))
    groups = spec.model_copy(update={"primary_key": ("account_id", "observed_at")})
    rows["account_id"] = [str(i % 10) for i in range(100)]
    clocks = dict(zip(keys(rows, groups), labels.values(), strict=True))
    with pytest.raises(ValueError, match="overlap"):
        partition(rows, groups, clocks)
    entity = groups.model_copy(
        update={"split": groups.split.model_copy(update={"strategy": "entity", "label_horizon": 0})}
    )
    held = partition(rows, entity, clocks)
    assert len({(m.unit, m.stage) for m in held.members}) == 10
    assert held.digest == partition(rows.iloc[::-1], entity, clocks).digest
    assert sum(held.counts.values()) == 100
    with pytest.raises(ValueError, match="gap"):
        partition(rows, entity, clocks, gap_hours=1)
