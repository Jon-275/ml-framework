"""Use tiny assignments only. The opt-in matrix runs under separate admission."""

import pytest
from examples.allocation.trials import benchmark, schedule, summary


def test_truncated_search() -> None:
    unseen = benchmark(12, 4, "dense", budget=0)
    assert unseen["termination"] == "stopped" and unseen["validation"] == "unverified"
    assert unseen["unresolved"] == 12
    seen = benchmark(12, 4, "dense", budget=1)
    assert seen["termination"] == "stopped" and seen["validation"] == "complete"
    assert seen["unresolved"] == 0


def test_paired_density_and_reconciliation() -> None:
    dense = benchmark(24, 4, "dense")
    sparse = benchmark(24, 4, "sparse", reverse=True)
    assert dense["inputs"] == sparse["inputs"]
    assert dense["possible"] == sparse["possible"] == 96
    assert dense["generated"] > sparse["generated"]
    for row in (dense, sparse):
        assert row["generated"] + row["rejected"] == row["possible"]
        assert row["repaired"] + row["queue"] == row["accounts"]
        assert row["queue"] >= row["queue_bound"]
        assert row["cpu_ms"] > 0 and row["peak_mib"] > 0
    assert len(schedule()) == 24
    with pytest.raises(ValueError):
        summary([dense])
