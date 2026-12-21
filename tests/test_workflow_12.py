"""Reconcile every approved ordinal without publishing keys, labels or a partial split."""

import csv
import io
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from ml_contracts import DatasetSpec
from ml_contracts.workflow import WorkflowSpec
from ml_delivery import intake
from ml_framework.data import DatasetSplit, split_dataset

DRAFT = Path(__file__).parent / "fixtures/workflow/renewal.json"


def _source(root: Path, count: int) -> tuple[bytes, WorkflowSpec]:
    folder = root / "fixture"
    intake.init_decision(folder, rows=count)
    draft = json.loads(DRAFT.read_bytes())
    mapping = json.loads((folder / "fields.json").read_bytes())
    draft["data"].update(
        expected_rows=count,
        cutoff=mapping["cutoff"],
        totals=[{"column": "usage", "expected": mapping["controls"][0]["expected"]}],
    )
    return (folder / "example.csv").read_bytes(), WorkflowSpec.model_validate_json(
        json.dumps(draft)
    )


def _bytes(rows: list[list[str]]) -> bytes:
    text = io.StringIO(newline="")
    csv.writer(text).writerows(rows)
    return text.getvalue().encode()


def _change(spec: WorkflowSpec, **data: Any) -> WorkflowSpec:
    draft = json.loads(spec.model_dump_json())
    draft["data"].update(data)
    return WorkflowSpec.model_validate_json(json.dumps(draft))


def test_c02(tmp_path: Path) -> None:
    """Keep old diagnostics and withhold both ambiguous records on the new path."""
    from ml_delivery.intake import inspect_rows

    payload, spec = _source(tmp_path, 10)
    folder = tmp_path / "fixture"
    old = intake.inspect_data(folder / "errors.csv", folder / "fields.json")
    assert (old["valid_rows"], old["rejected_rows"]) == (8, 2)
    report = inspect_rows((folder / "errors.csv").read_bytes(), spec)
    details = report.details
    assert not report.data_valid and report.watermark is None
    assert (details["total"], details["accepted"], details["rejected"]) == (10, 7, 3)
    assert details["exclusions"] == {"duplicate_key": 2, "late_feature": 1}
    assert details["split_counts"] is details["training_profile"] is None
    assert [row.ordinal for row in report.ordinals] == list(range(1, 11))
    assert [row.ordinal for row in report.ordinals if row.status == "invalid"] == [1, 2, 4]
    valid = inspect_rows(payload, spec)
    assert valid.data_valid and valid.watermark
    changed = _change(spec, totals=[{"column": "usage", "expected": "-1"}])
    mismatch = inspect_rows(payload, changed)
    assert not mismatch.data_valid and mismatch.watermark is None
    assert mismatch.details["rejected"] == 0
    assert mismatch.details["exclusions"] == {"total_mismatch": 1}
    rows = list(csv.reader(payload.decode().splitlines()))
    rows[1][3] = rows[-1][1]
    late = inspect_rows(_bytes(rows), spec)
    assert not late.data_valid and late.watermark is None
    assert late.ordinals[0].reasons == ("late_feature",)


def test_provisional_split_and_disclosure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ml_delivery.intake import inspect_rows

    payload, spec = _source(tmp_path, 1500)
    original = split_dataset

    def guarded(frame: pd.DataFrame, dataset: DatasetSpec) -> DatasetSplit:
        assert dataset.target is None and "renewed" not in frame.columns
        return original(frame, dataset)

    monkeypatch.setattr(intake, "split_dataset", guarded)
    monkeypatch.chdir(tmp_path)
    before = set(tmp_path.rglob("*"))
    report = inspect_rows(payload, spec)
    assert report.data_valid and report.watermark
    assert report.details["split_counts"] == {
        "train": 900,
        "validation": 300,
        "audit": 300,
        "purged": 0,
    }
    profile = report.details["training_profile"]
    assert isinstance(profile, dict) and profile["rows"] == 900
    assert profile["partition"] == "train"
    profile["rows"] = 0
    assert report.details == inspect_rows(payload, spec).details
    rows = list(csv.reader(payload.decode().splitlines()))
    for row in rows[901:]:
        row[4] = str(1 - int(row[4]))
    rows[-1][0] = "PRIVATE_KEY"
    rows[901][2], rows[-1][2] = "100000", str(int(rows[-1][2]) + int(rows[901][2]) - 100000)
    altered = inspect_rows(_bytes(rows), spec)
    assert altered.data_valid and altered.watermark != report.watermark
    assert altered.details == report.details
    assert "PRIVATE_KEY" not in json.dumps(altered.details)
    assert set(tmp_path.rglob("*")) == before


def test_revision_and_coverage(tmp_path: Path) -> None:
    from ml_delivery.intake import inspect_rows

    payload, spec = _source(tmp_path, 100)
    original = inspect_rows(payload, spec)
    updated = inspect_rows(payload, _change(spec, revision="example-v2"))
    assert updated.data_valid and updated.watermark != original.watermark
    rows = list(csv.reader(payload.decode().splitlines()))
    shuffled = inspect_rows(_bytes([rows[0], *reversed(rows[1:])]), spec)
    assert shuffled.watermark != original.watermark and shuffled.details == original.details
    rows[1][2], rows[2][2] = rows[2][2], rows[1][2]
    backfill = inspect_rows(_bytes(rows), spec)
    assert backfill.data_valid and backfill.watermark != original.watermark
    partial = inspect_rows(_bytes([rows[0], *rows[2:]]), spec)
    assert not partial.data_valid and partial.watermark is None
    assert partial.details["split_counts"] is None
    assert "ROW_COUNT_ONLY" in inspect_rows(payload, _change(spec, totals=[])).limitations
    structural = inspect_rows(b"PRIVATE,other\n1,2\n", spec)
    assert not structural.data_valid and structural.details["total"] is None
    assert not structural.ordinals and "PRIVATE" not in json.dumps(structural.details)


def test_overlap_and_maturity(tmp_path: Path) -> None:
    from ml_delivery.intake import inspect_rows

    payload, spec = _source(tmp_path, 10)
    rows = list(csv.reader(payload.decode().splitlines()))
    rows[1][0] = rows[3][0] = rows[2][0]
    rows[1][3] = rows[2][1]
    rows[2][4] = "2"
    rows.insert(1, [])
    result = inspect_rows(_bytes(rows), spec)
    assert result.details["rejected"] == 3
    assert result.details["exclusions"] == {
        "duplicate_key": 3,
        "late_feature": 1,
        "invalid_value": 1,
    }
    assert set(result.ordinals[0].reasons) == {"duplicate_key", "late_feature"}
    assert result.ordinals[0].row == 3
    rows = list(csv.reader(payload.decode().splitlines()))
    rows[6][5] = rows[8][1]
    assert inspect_rows(_bytes(rows), spec).details["exclusions"] == {"train_label_too_late": 1}
    edited = json.loads(spec.model_dump_json())
    edited["split"]["gap_hours"] = 1
    result = inspect_rows(payload, WorkflowSpec.model_validate_json(json.dumps(edited)))
    assert result.details["exclusions"] == {
        "train_label_too_late": 1,
        "validation_label_too_late": 1,
    }


def test_failed_control_and_small_population(tmp_path: Path) -> None:
    """Never claim a reconciled sum when a contributing cell could not be parsed."""
    from ml_delivery.intake import inspect_rows

    payload, spec = _source(tmp_path, 10)
    valid = inspect_rows(payload, spec)
    profile = valid.details["training_profile"]
    assert isinstance(profile, dict) and profile["coverage"] is profile["features"] is None
    assert valid.limitations == ("TRAINING_COVERAGE_WITHHELD",)
    rows = list(csv.reader(payload.decode().splitlines()))
    partial = sum(int(row[2]) for row in rows[2:])
    rows[1][2] = "private"
    result = inspect_rows(
        _bytes(rows), _change(spec, totals=[{"column": "usage", "expected": str(partial)}])
    )
    reconcile = result.details["reconciliation"]
    assert not result.data_valid and "private" not in json.dumps(result.details)
    assert isinstance(reconcile, dict) and reconcile["totals_match"] is None


def test_no_file_access(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The source alias is metadata. No code should open it or create a directory."""
    from ml_delivery.intake import inspect_rows

    payload, spec = _source(tmp_path, 10)

    def denied(*args: object, **kwargs: object) -> None:
        raise AssertionError("unexpected file access")

    monkeypatch.setattr(Path, "open", denied)
    monkeypatch.setattr(Path, "mkdir", denied)
    assert inspect_rows(payload, spec).data_valid


def test_distinct_actions(tmp_path: Path) -> None:
    """Keep different corrective actions under the same error code visible."""
    payload, spec = _source(tmp_path, 10)
    rows = list(csv.reader(io.StringIO(payload.decode())))
    rows[1][1] = "bad date"
    rows[2][2] = "bad integer"
    details = intake.inspect_rows(_bytes(rows), spec).details
    issues = details["issues"]
    assert isinstance(issues, list)
    actions = {
        item["action"]
        for item in issues
        if isinstance(item, dict) and item["code"] == "invalid_value"
    }
    assert actions == {"Supply a valid datetime.", "Supply a valid integer."}
