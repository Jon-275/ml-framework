"""Require queue, lock, restore and retry evidence for synthetic destinations only."""

from pathlib import Path
from unittest.mock import patch

import pytest
from examples import recovery_profile as drill


def test_recovery_profiles_have_matching_logical_results(tmp_path: Path) -> None:
    outcomes = []
    for interrupted in (0, 1):
        with patch("socket.socket.connect", side_effect=AssertionError):
            result = drill.profile(tmp_path, 180, 1, interrupted)
        assert result.elapsed_ms > result.queue_ms > 0
        assert result.elapsed_ms > result.restore_ms > 0
        assert result.wait_ms > 0
        assert result.writer_retries == interrupted
        assert result.calls == 1 + interrupted and result.receipts == 1
        assert result.original == result.restored
        assert result.prediction and result.inventory
        outcomes.append((result.source, result.digest, result.occurrence))
        assert not list(tmp_path.iterdir())
    assert outcomes[0] == outcomes[1]


@pytest.mark.parametrize("fault", ["missing", "altered"])
def test_mismatched_inventory_cannot_close_a_recovery(tmp_path: Path, fault: str) -> None:
    from ml_adapters.control import saved_inventory

    original = saved_inventory

    def damage(database: Path, run_id: str, attempt: int) -> object:
        actual = original(database, run_id, attempt)
        if database.parent.name != "restored":
            return actual
        assert actual is not None
        if fault == "missing":
            return None
        return actual.model_copy(update={"result_digest": "0" * 64})

    with (
        patch.object(drill, "saved_inventory", damage),
        pytest.raises(ValueError, match="inventory"),
    ):
        drill.profile(tmp_path, 180, 1, 0)
    assert not list(tmp_path.iterdir())


def test_recorded_recovery_has_no_lost_generation() -> None:
    import csv

    from examples.capacity_summary import recovery_summary

    root = Path(__file__).resolve().parents[1] / "examples/fixtures/measurements/capacity"
    editions = []
    for filename in ("recovery.csv", "recovery-corrected.csv", "recovery-final.csv"):
        with (root / filename).open() as source:
            records = list(csv.DictReader(source))
        summary = recovery_summary(records)
        with (root / f"{Path(filename).stem}-expected.csv").open() as stream:
            expected = "\n".join("| " + " | ".join(row) + " |" for row in csv.reader(stream))
        assert summary == expected
        editions.append(records)
    for cases in zip(*editions, strict=True):
        # Changed package source invalidates each runtime binding even with stable scores.
        assert len({case["source"] for case in cases}) == len(editions)
        for key in ("digest", "prediction", "inventory", "occurrence"):
            assert len({case[key] for case in cases}) == 1
    records = editions[-1]
    with pytest.raises(ValueError):
        recovery_summary(records[:-1])
    for field, replacement in (
        ("source", "0" * 64),
        ("digest", "0" * 64),
        ("prediction", "0" * 64),
        ("inventory", "0" * 64),
        ("restored", "0" * 64),
        ("calls", "2"),
        ("receipts", "2"),
        ("queue_ms", "nan"),
        ("wait_ms", "0"),
        ("restore_ms", "0"),
        ("status", "error"),
    ):
        with pytest.raises(ValueError):
            recovery_summary([{**records[0], field: replacement}, *records[1:]])


def test_failed_checkpoint_requires_stopped_writer(tmp_path: Path) -> None:
    """A held snapshot delays checkpoint, then only committed effects survive."""
    import sqlite3
    from contextlib import closing

    db = tmp_path / "control.sqlite"
    result = drill.checkpoint_drill(db)
    assert result.wait_ms > 0 and result.blocked and result.committed == ("accepted",)
    with closing(sqlite3.connect(db)) as reader:
        assert reader.execute("PRAGMA quick_check").fetchone() == ("ok",)
        assert reader.execute("SELECT * FROM checkpoint_probe").fetchall() == [("accepted",)]
    with pytest.raises(ValueError, match="existing"):
        drill.checkpoint_drill(db)
