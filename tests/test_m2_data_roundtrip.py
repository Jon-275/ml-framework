"""Offline decision and mapped dataset acceptance tests."""

import json
from pathlib import Path

import pytest
from ml_adapters.snapshots import SnapshotStore
from ml_delivery.intake import (
    freeze_data,
    init_decision,
    inspect_data,
    plan_decision,
)


def test_draft(tmp_path: Path) -> None:
    folder = tmp_path / "starter"
    init_decision(folder)
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    with pytest.raises(FileExistsError):
        init_decision(folder)
    plan = plan_decision(folder)
    assert "missing business_owner" in plan["blockers"]
    assert not plan["authorized"]
    assert before == {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    ("file", "field", "bad"),
    [
        ("decision", "unknown", False),
        ("decision", "horizon_days", 0),
        ("decision", "model_ids", ["renewal", "renewal"]),
        ("output", "primary_key", ["usage"]),
        ("fields", "timezone", "floating"),
        ("operations", "review_interval_days", -1),
    ],
)
def test_invalid_package(tmp_path: Path, file: str, field: str, bad: object) -> None:
    folder = tmp_path / "starter"
    init_decision(folder)
    path = folder / f"{file}.json"
    path.write_text(json.dumps({**json.loads(path.read_bytes()), field: bad}))
    with pytest.raises(ValueError):
        plan_decision(folder)


def test_data_roundtrip(tmp_path: Path) -> None:
    folder = tmp_path / "starter"
    init_decision(folder)
    mapping = folder / "fields.json"
    bad = folder / "errors.csv"
    report = inspect_data(bad, mapping)
    assert (report["input_rows"], report["valid_rows"], report["rejected_rows"]) == (10, 8, 2)
    assert {i["code"] for i in report["issues"]} == {"duplicate_key", "late_feature"}
    with pytest.raises(ValueError):
        freeze_data(tmp_path, bad, mapping, "check")
    assert not (tmp_path / "snapshots").exists()
    good = folder / "example.csv"
    first = freeze_data(tmp_path, good, mapping, "check")
    assert first.reference.row_count == 10
    _, frame = SnapshotStore(tmp_path / "snapshots").load("check")
    assert frame.account_id.iloc[0] == "0001"
    header, *rows = good.read_text().splitlines()
    good.write_text("\n".join([header, *reversed(rows)]))
    assert first == freeze_data(tmp_path, good, mapping, "check")
    good.write_text(good.read_text().replace("0001", "0101"))
    with pytest.raises(ValueError, match="lineage"):
        freeze_data(tmp_path, good, mapping, "check")
