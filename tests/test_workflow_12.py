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
    delayed = inspect_rows(_bytes(rows), spec)
    # A complete label observed after a provisional boundary belongs to a
    # purge within accepted rows. A label after the source cutoff is invalid.
    assert delayed.data_valid and delayed.details["accepted"] == 10
    assert delayed.ordinals[5].status == "accepted"
    assert delayed.ordinals[5].reasons == ("train_label_too_late",)
    rejection = delayed.details["reconciliation"]
    assert isinstance(rejection, dict) and rejection["purges"] == {"train_label_too_late": 1}
    assert delayed.details["split_counts"] == {"train": 5, "validation": 2, "audit": 2, "purged": 1}
    edited = json.loads(spec.model_dump_json())
    edited["split"]["gap_hours"] = 1
    result = inspect_rows(payload, WorkflowSpec.model_validate_json(json.dumps(edited)))
    assert result.data_valid and result.details["exclusions"] == {}
    check = result.details["reconciliation"]
    assert isinstance(check, dict) and check["purges"] == {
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


def test_elapsed_maturity_not_period_count(tmp_path: Path) -> None:
    """Ten weekly observations with 48-hour outcomes need no purges."""
    from datetime import UTC, datetime, timedelta

    payload, spec = _source(tmp_path, 10)
    rows = list(csv.reader(io.StringIO(payload.decode())))
    for i, row in enumerate(rows[1:]):
        observed = datetime(1990, 1, 1, tzinfo=UTC) + timedelta(days=7 * i)
        row[1] = row[3] = observed.isoformat()
        row[5] = (observed + timedelta(hours=48)).isoformat()
    draft = json.loads(spec.model_dump_json())
    draft["purpose"]["horizon_hours"] = 48
    draft["data"]["cutoff"] = rows[-1][5]
    for gap in (0, 120, 121):
        draft["split"]["gap_hours"] = gap
        result = intake.inspect_rows(
            _bytes(rows), WorkflowSpec.model_validate_json(json.dumps(draft))
        )
        assert result.data_valid
        late = int(gap > 120)
        assert result.details["split_counts"] == {
            "train": 6 - late,
            "validation": 2 - late,
            "audit": 2,
            "purged": late * 2,
        }
        assert result.details["accepted"] == 10


def _calibrated(spec: WorkflowSpec, count: int = 200) -> WorkflowSpec:
    """Apply only the profile changes in the approved calibrated design."""
    draft = json.loads(spec.model_dump_json())
    draft["calibration"] = dict(
        mode="isotonic-clip-v1", partition="development_tail", rows=count, minimum_per_class=20
    )
    draft["evaluation"].update(
        policy="probability", primary="brier", direction="minimize", secondary=["roc_auc"]
    )
    return WorkflowSpec.model_validate_json(json.dumps(draft))


def test_calibration_tail_excluded_from_training(tmp_path: Path) -> None:
    from ml_delivery import Workflow

    payload, spec = _source(tmp_path, 1500)
    spec = _calibrated(_change(spec, totals=[{"column": "usage", "expected": "1"}]))
    rows = list(csv.reader(io.StringIO(payload.decode())))
    for row in rows[1:]:
        row[2] = "0"
    rows[701][2] = "1"
    first = intake.inspect_rows(_bytes(rows), spec)
    rows[701][2], rows[901][2] = "0", "1"
    reversed_rows = _bytes([rows[0], *reversed(rows[1:])])
    second = intake.inspect_rows(reversed_rows, spec)
    assert first.data_valid and second.data_valid
    assert first.details["training_profile"] == second.details["training_profile"]
    assert first.details["split_counts"] == {
        "train": 700,
        "calibration": 200,
        "validation": 300,
        "audit": 300,
        "purged": 0,
    }
    profile = first.details["training_profile"]
    assert isinstance(profile, dict) and profile["rows"] == 700
    assert profile["features"] == [{"field": "data.fields[2]", "constant": True}]
    assert first.watermark != intake.inspect_rows(_bytes(rows), _calibrated(spec, 100)).watermark
    path = tmp_path / "fixture" / "model.json"
    path.write_text(spec.model_dump_json())
    (path.parent / "example.csv").write_bytes(reversed_rows)
    check = (
        Workflow.load(str(path), workspace=str(tmp_path / "unused")).check_data().require_valid()
    )
    figure = check.split_view()
    assert dict(figure.counts) == first.details["split_counts"]
    html = figure._repr_html_()
    assert html.count("<span") == 5 and "calibration" in html and ">200<" in html


@pytest.mark.parametrize("fault", ["actual_tail", "tie", "insufficient", "no_fit"])
def test_invalid_calibration(tmp_path: Path, fault: str) -> None:
    payload, spec = _source(tmp_path, 1500)
    rows = list(csv.reader(io.StringIO(payload.decode())))
    count = 890 if fault == "actual_tail" else 200
    if fault == "actual_tail":
        # Fewer distinct times in the holdout shrink actual development
        # below the nominal 900, though the total file still has 1,500 rows.
        for row in rows[-100:]:
            row[1] = row[3] = rows[1400][1]
    if fault == "tie":
        rows[701][1] = rows[701][3] = rows[700][1]
    if fault == "insufficient":
        for row in rows[701:901]:
            row[4] = "0"
    if fault == "no_fit":
        for row in rows[1:701]:
            row[4] = "1"
    check = intake.inspect_rows(_bytes(rows), _calibrated(spec, count))
    assert not check.data_valid and check.watermark is None
    assert check.details["exclusions"] == {"invalid_calibration": 1}
    assert check.details["split_counts"] is check.details["training_profile"] is None


def test_repeated_entity_without_history(tmp_path: Path) -> None:
    payload, spec = _source(tmp_path, 1500)
    rows = list(csv.reader(io.StringIO(payload.decode())))
    spec = _change(spec, key=["account_id", "observed_at"])
    assert intake.inspect_rows(payload, spec).data_valid
    rows[901][0] = rows[1201][0] = rows[1][0]
    check = intake.inspect_rows(_bytes(rows), spec)
    assert not check.data_valid and check.watermark is None
    assert check.details["exclusions"] == {"repeated_entity": 3}
    assert check.details["rejected"] == 3
    assert [r.ordinal for r in check.ordinals if r.status == "invalid"] == [1, 901, 1201]


def test_calibration_support_after_purges(tmp_path: Path) -> None:
    """Use actual retained support, without substituting validation or audit outcomes."""
    payload, spec = _source(tmp_path, 1500)
    rows = list(csv.reader(io.StringIO(payload.decode())))
    spec = _calibrated(spec)
    for i, row in enumerate(rows[701:901]):
        row[4] = str(int(i < 20))
    valid = intake.inspect_rows(_bytes(rows), spec)
    assert valid.data_valid
    rows[700][5] = rows[702][1]
    rows[899][5] = rows[902][1]
    rows[1200][5] = rows[1202][1]
    purged = intake.inspect_rows(_bytes(rows), spec)
    assert purged.data_valid and purged.details["accepted"] == 1500
    assert purged.details["split_counts"] == {
        "train": 699,
        "calibration": 199,
        "validation": 299,
        "audit": 300,
        "purged": 3,
    }
    reconciliation = purged.details["reconciliation"]
    assert isinstance(reconciliation, dict) and reconciliation["purges"] == {
        "train_label_too_late": 1,
        "calibration_label_too_late": 1,
        "validation_label_too_late": 1,
    }
    for row in rows[901:]:
        row[4] = str(1 - int(row[4]))
    assert intake.inspect_rows(_bytes(rows), spec).details == purged.details
    rows[701][5] = rows[902][1]
    insufficient = intake.inspect_rows(_bytes(rows), spec)
    assert not insufficient.data_valid and insufficient.details["exclusions"] == {
        "invalid_calibration": 1
    }
