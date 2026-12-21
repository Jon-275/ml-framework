"""Check private prediction transfers before any simulated receiver writes."""

from dataclasses import replace
from pathlib import Path

import pytest


def test_handoff(tmp_path: Path) -> None:
    """Distinguish explicitly missing sites from duplicate, stale or incomplete transfers."""
    from tests.test_workflow_consumer import project, score_sites, swap

    batch = score_sites(tmp_path)
    rows = batch.rows
    assert project(batch, batch.digest()) == {"A": 9, "B": 7, "C": 3, "D": 1, "E": None}
    for changed in (
        replace(batch, rows=rows[:-1]),
        replace(batch, rows=(*rows, rows[0])),
        replace(batch, rows=(*rows[:-1], rows[0])),
        replace(batch, excluded=()),
        replace(batch, generation=1),
        replace(batch, unit="minutes"),
        replace(batch, uncertainty="account"),
        replace(batch, horizon_days=30),
        replace(batch, cutoff="2026-12-31"),
    ):
        with pytest.raises(ValueError):
            project(changed, changed.digest())
    for changed in (replace(batch, run="0" * 64), replace(batch, model="0" * 64)):
        with pytest.raises(ValueError):
            project(changed, batch.digest())
    assert not (tmp_path / "receiver").exists()
    swap(tmp_path, batch, batch.digest())
