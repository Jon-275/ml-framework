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


def test_matrix_readback_and_pressure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import json
    from dataclasses import replace

    from examples import capacity_profiles
    from examples.allocation import trials

    host = capacity_profiles.Host("Apple M5 Pro", "26.7.3", "arm64", "3.12.16", 15, 24, 8, 30, 1, 1)
    monkeypatch.setattr(trials, "schedule", lambda: ((1, 12, 4, "dense"),))
    monkeypatch.setattr(trials, "observe", lambda: host)
    assert trials.main(["--case", "0"]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(summary(rows)) == 2
    for bad in [
        {"moves": 99},
        {"lost": -1},
        {"cpu_ms": -1},
        {"peak_mib": float("nan")},
        {"after": rows[1]["after"] | {"available_gib": 1}},
        {"queue_bound": 13},
        {"generated": -1},
        {"moves": rows[1]["moves"] + 1},
    ]:
        with pytest.raises(ValueError):
            summary([rows[0], rows[1] | bad])
    rows[1]["signature"] = "different"
    with pytest.raises(ValueError):
        summary(rows)
    monkeypatch.setattr(trials, "observe", lambda: replace(host, pressure=2))
    assert trials.main(["--case", "0"]) == 2
    assert "memory pressure" in capsys.readouterr().out


def test_timed_out_case_keeps_complete_observations(capsys: pytest.CaptureFixture[str]) -> None:
    import json
    import subprocess
    from unittest.mock import patch

    from examples.allocation import trials

    fault = subprocess.TimeoutExpired("case", 135, output=b'{"run":"cold"}\n{"run":"wa')
    with patch.object(subprocess, "run", side_effect=fault):
        assert trials.main(["--matrix"]) == 2
    assert [json.loads(line) for line in capsys.readouterr().out.splitlines()] == [
        {"run": "cold"},
        {"case": 0, "failed": True, "timeout": 135},
    ]
