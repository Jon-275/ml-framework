"""Analysts can locate invalid records without seeing private input in errors."""

import csv
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from ml_contracts import DatasetSpec
from ml_contracts.csv_format import MAX_ISSUES, CSVValidationError, parse_csv
from ml_delivery.cli import main
from ml_delivery.intake import freeze_data, init_decision, inspect_data
from ml_framework.data import split_dataset
from ml_framework.profile import training_profile


def starter(root: Path) -> tuple[Path, Path]:
    folder = root / "PRIVATE"
    init_decision(folder)
    return folder / "example.csv", folder / "fields.json"


def cli(
    root: Path, command: str, capsys: pytest.CaptureFixture[str], code: int = 0
) -> dict[str, object]:
    folder = root / "PRIVATE"
    args = ["--workspace", str(root), "--verbose", command]
    if command == "profile-data":
        args.extend(["--snapshot", "saved", "--task", "classification"])
    else:
        args.extend(
            ["--input", str(folder / "example.csv"), "--mapping", str(folder / "fields.json")]
        )
        if command == "freeze-data":
            args.extend(["--snapshot", "new"])
    assert main(args) == code
    out, err = capsys.readouterr()
    assert "PRIVATE" not in out + err and "Traceback" not in out + err
    assert (not out and len(err.splitlines()) == 1) if code else (not err and out)
    result = json.loads(out or err)
    assert isinstance(result, dict)
    return result


def test_overlapping_errors_and_recovery(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source, mapping = starter(tmp_path)
    original = source.read_bytes()
    freeze_data(tmp_path, source, mapping, "saved")
    prior = tmp_path / "snapshots/saved"
    before = {p: p.read_bytes() for p in prior.iterdir()}
    rows = list(csv.reader(source.read_text().splitlines()))
    for row in rows[1:4]:
        row[0] = "PRIVATE\nkey"
    rows[1][-1] = rows[1][1]
    rows[2][-1] = "1990-01-12T00:00:00Z"
    rows.insert(2, [])
    with source.open("w", newline="") as stream:
        csv.writer(stream).writerows(rows)
    report = inspect_data(source, mapping)
    assert report == cli(tmp_path, "inspect-data", capsys)
    assert report["issue_counts"] == {"duplicate_key": 2, "immature_label": 2}
    assert report["rejected_rows"] == 3
    duplicates = [
        (i["row"], i["first_row"]) for i in report["issues"] if i["code"] == "duplicate_key"
    ]
    assert duplicates == [(4, 2), (5, 2)]
    actions = [i["action"] for i in report["issues"] if i["code"] == "immature_label"]
    assert "horizon" in actions[0] and "cutoff" in actions[1]
    assert cli(tmp_path, "freeze-data", capsys, 2)["code"] == "INVALID_INPUT"
    assert before == {p: p.read_bytes() for p in prior.iterdir()}
    assert not (prior.parent / "new").exists()
    source.write_bytes(original)
    assert inspect_data(source, mapping)["issue_counts"] == {}
    assert cli(tmp_path, "freeze-data", capsys)["kind"] == "snapshot-manifest"


def test_file_controls_and_truncated_structure(tmp_path: Path) -> None:
    source, mapping = starter(tmp_path)
    data = json.loads(mapping.read_bytes())
    data["controls"][0]["expected"] = "0"
    mapping.write_text(json.dumps(data))
    report = inspect_data(source, mapping)
    assert report["rejected_rows"] == 0 and report["issue_counts"] == {"total_mismatch": 1}
    assert report["issues"][0]["row"] == 0
    with pytest.raises(ValueError):
        freeze_data(tmp_path, source, mapping, "bad")
    source.write_text(source.read_text().splitlines()[0] + "\n" + "a,b\n" * (MAX_ISSUES + 3))
    report = inspect_data(source, mapping)
    assert report["rejected_rows"] is report["input_rows"] is None
    assert report["issue_counts"] == {"CSV_FIELD_COUNT": MAX_ISSUES}
    assert report["omitted_issues"] == 3
    with pytest.raises(CSVValidationError) as error:
        parse_csv(source.read_bytes())
    assert f"{MAX_ISSUES + 3} problem" in str(error.value)
    assert f"and {MAX_ISSUES + 3 - 10} more" in str(error.value)
    assert report["issues"][-1]["code"] == "CSV_TOO_MANY_ISSUES"
    assert not (tmp_path / "snapshots").exists()


def test_unit_positions_precede_csv_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source, mapping = starter(tmp_path)
    data = json.loads(mapping.read_bytes())
    data["fields"][2]["unit"] = "PRIVATE"
    mapping.write_text(json.dumps(data))
    assert inspect_data(source, mapping)["issues"] == []
    spec = DatasetSpec.model_validate_json(json.dumps(data["dataset"]))
    schema = spec.to_feature_schema().model_dump(mode="json")
    schema["features"][0]["unit"] = "sessions"
    data["dataset"]["feature_schema"] = schema
    data["fields"][1]["unit"] = "PRIVATE"
    mapping.write_text(json.dumps(data))
    source.unlink()
    error = cli(tmp_path, "inspect-data", capsys, 2)
    message = str(error["message"])
    assert error["code"] == "INVALID_CONTRACT" and "2 unit" in message
    assert "fields[1].unit" in message and "fields[2].unit" in message
    assert "UTC" in message


def test_private_timing_names_and_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source, mapping = starter(tmp_path)
    data = json.loads(mapping.read_bytes())
    data["mature_at"] = "PRIVATE-M"
    data["fields"][2]["available_at"] = "PRIVATE-A"
    mapping.write_text(json.dumps(data))
    rows = list(csv.reader(source.read_text().splitlines()))
    rows[0][3], rows[0][5] = "PRIVATE-A", "PRIVATE-M"
    rows[2][3] = rows[4][5] = "PRIVATE-cell"
    with source.open("w", newline="") as stream:
        csv.writer(stream).writerows(rows)
    report = inspect_data(source, mapping)
    assert [i["field"] for i in report["issues"]] == ["fields[2].available_at", "mature_at"]
    assert report == cli(tmp_path, "inspect-data", capsys)
    mapping.write_text('{"PRIVATE":1,"PRIVATE":2}')
    assert cli(tmp_path, "inspect-data", capsys, 2)["code"] == "INVALID_INPUT"
    mapping.unlink()
    assert cli(tmp_path, "inspect-data", capsys, 2)["code"] == "IO_ERROR"
    with patch("ml_delivery.intake_cli.inspect_data", side_effect=RuntimeError("PRIVATE")):
        assert cli(tmp_path, "inspect-data", capsys, 2)["code"] == "OPERATION_BLOCKED"
    with patch("ml_delivery.intake_cli.inspect_data", side_effect=KeyError("PRIVATE")):
        assert cli(tmp_path, "inspect-data", capsys, 2)["code"] == "INTERNAL_ERROR"


@pytest.mark.parametrize("entities", [9, 10])
def test_support_uses_distinct_training_entities_only(tmp_path: Path, entities: int) -> None:
    _, mapping = starter(tmp_path)
    spec = DatasetSpec.model_validate_json(json.dumps(json.loads(mapping.read_bytes())["dataset"]))
    spec = spec.model_copy(update={"primary_key": ("account_id", "observed_at")})
    frame = pd.DataFrame(
        dict(
            account_id=[f"PRIVATE-{(i // 2) % entities}" for i in range(60)],
            observed_at=pd.date_range("2025-01-01", periods=60, tz="UTC"),
            usage=list(range(60)),
            renewed=[0, 1] * 30,
        )
    )
    result = training_profile(frame, spec, "classification")
    assert "PRIVATE" not in json.dumps(result)
    assert result["support_unit"] == "entities"
    assert result["issue_counts"]["warnings"] == len(result["warnings"])
    assert result["issue_counts"]["blockers"] == len(result["blockers"])
    assert result["issue_counts"]["withheld"] == (2 if entities < 10 else 0)
    assert (result["target"]["positives"] is None) == (entities < 10)
    assert (result["features"]["usage"]["quartiles"] is None) == (entities < 10)
    if entities < 10:
        assert "10" in result["guidance"]["low_class_support"]
    train = split_dataset(frame, spec).train
    future = ~frame.observed_at.isin(train.observed_at)
    frame.loc[future, "renewed"] = 1 - frame.loc[future, "renewed"]
    frame.loc[future, "usage"] = 999999
    assert training_profile(frame.sample(frac=1), spec, "classification") == result


def test_profile_guidance_and_damaged_snapshot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source, mapping = starter(tmp_path)
    freeze_data(tmp_path, source, mapping, "saved")
    result = cli(tmp_path, "profile-data", capsys)
    assert result["rows"] == 6 and result["authorized"] is False
    assert result["issue_counts"] == {"warnings": 2, "blockers": 0, "withheld": 2}
    assert result["withheld_by_reason"] == {"low_class_support": 1, "low_numeric_support": 1}
    path = tmp_path / "snapshots/saved/data.parquet"
    path.write_bytes(b"PRIVATE")
    assert cli(tmp_path, "profile-data", capsys, 2)["code"] == "INVALID_INPUT"
    assert path.read_bytes() == b"PRIVATE"


@pytest.mark.parametrize("unit", ["", " ", None])
def test_blank_units_are_positions_not_private_values(
    tmp_path: Path, unit: str | None, capsys: pytest.CaptureFixture[str]
) -> None:
    _, mapping = starter(tmp_path)
    data = json.loads(mapping.read_bytes())
    data["fields"][3]["unit"] = unit
    mapping.write_text(json.dumps(data))
    error = cli(tmp_path, "inspect-data", capsys, 2)
    assert error["field"] == "fields[3].unit" and error["code"] == "INVALID_CONTRACT"


def test_suppression_reasons_are_not_class_counts() -> None:
    from ml_contracts import ColumnSpec, SplitSpec

    spec = DatasetSpec(
        dataset_id="source",
        columns=(
            ColumnSpec(name="id", dtype="integer"),
            ColumnSpec(name="usage", dtype="float", nullable=True),
            ColumnSpec(
                name="outcome", dtype="integer", nullable=True, availability="after_outcome"
            ),
        ),
        features=("id", "usage"),
        primary_key=("id",),
        target="outcome",
        split=SplitSpec(strategy="random"),
    )
    frame = pd.DataFrame({"id": list(range(40)), "usage": [None] * 40, "outcome": [None] * 40})
    reg = training_profile(frame, spec, "regression")
    assert reg["support_unit"] == "rows"
    assert reg["withheld_by_reason"] == {"identifier": 1, "low_numeric_support": 2}
    assert reg["issue_counts"] == {"warnings": 0, "blockers": 1, "withheld": 3}
    binary = training_profile(frame, spec, "classification")
    assert "Both classes" in binary["guidance"]["only_one_class"]
    assert binary["target"]["minority_support"] is None
    unlabelled = spec.model_copy(update={"target": None})
    grouped = training_profile(frame, unlabelled, "clustering")
    assert grouped["withheld_by_reason"] == {"identifier": 1, "low_numeric_support": 1}


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_extreme_values_report_unavailable_quartiles_without_warning() -> None:
    from ml_contracts import ColumnSpec, SplitSpec

    spec = DatasetSpec(
        dataset_id="scale",
        columns=(ColumnSpec(name="id", dtype="integer"), ColumnSpec(name="usage", dtype="float")),
        features=("usage",),
        primary_key=("id",),
        split=SplitSpec(strategy="random"),
    )
    frame = pd.DataFrame({"id": list(range(40)), "usage": 1.7e308})
    train = split_dataset(frame, spec).train
    frame.loc[frame.id.isin(train.id.iloc[: len(train) // 2]), "usage"] = -1.7e308
    profile = training_profile(frame, spec, "clustering")
    assert profile["features"]["usage"]["quartiles"] is None
    assert profile["withheld_by_reason"] == {"nonfinite_quartiles": 1}
    assert "scale" in profile["guidance"]["nonfinite_quartiles"]


def test_incomplete_snapshot_keeps_error_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source, mapping = starter(tmp_path)
    freeze_data(tmp_path, source, mapping, "new")
    folder = tmp_path / "snapshots/new"
    (folder / "manifest.json").unlink()
    saved = (folder / "data.parquet").read_bytes()
    error = cli(tmp_path, "freeze-data", capsys, 2)
    assert (error["code"], error["field"]) == ("SNAPSHOT_NOT_FOUND", "snapshot")
    assert (folder / "data.parquet").read_bytes() == saved
    assert not (folder / "manifest.json").exists()


def test_missing_dependency_keeps_error_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    starter(tmp_path)
    with patch("pandas.DataFrame.to_parquet", side_effect=ImportError("PRIVATE", name="PRIVATE")):
        assert cli(tmp_path, "freeze-data", capsys, 2)["code"] == "MISSING_DEPENDENCY"
    assert not list((tmp_path / "snapshots").iterdir())


@pytest.mark.parametrize("verbose", [False, True])
def test_profile_unknown_snapshot_is_private_and_read_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], verbose: bool
) -> None:
    """A missing manifest has a specific error, unlike invalid IDs or damaged bytes."""
    source, mapping = starter(tmp_path)
    root = tmp_path / "snapshots"

    def check(snapshot: str, code: str) -> None:
        """Verify repeatable, private diagnostics and unchanged workspace contents."""
        args = ["--workspace", str(tmp_path)] + (["--verbose"] if verbose else [])
        args.extend(["profile-data", "--snapshot", snapshot, "--task", "classification"])
        before = {p: p.read_bytes() if p.is_file() else None for p in tmp_path.rglob("*")}
        for _ in range(2):
            assert main(args) == 2
            out, err = capsys.readouterr()
            assert not out and len(err.splitlines()) == 1
            assert all(x not in err for x in ("Traceback", "private-", str(tmp_path), "PRIVATE"))
            error = json.loads(err)
            assert error["code"] == code
            if code == "SNAPSHOT_NOT_FOUND":
                assert error["field"] == "snapshot"
        assert before == {p: p.read_bytes() if p.is_file() else None for p in tmp_path.rglob("*")}

    check("private-request", "SNAPSHOT_NOT_FOUND")
    check("../private-invalid", "INVALID_INPUT")
    root.write_text("PRIVATE")
    check("private-request", "INVALID_INPUT")
    root.unlink()
    root.mkdir()
    check("private-request", "SNAPSHOT_NOT_FOUND")
    freeze_data(tmp_path, source, mapping, "private-sibling")
    check("private-request", "SNAPSHOT_NOT_FOUND")
    folder = root / "private-sibling"
    data = folder / "data.parquet"
    original = data.read_bytes()
    data.unlink()
    check("private-sibling", "INVALID_INPUT")
    data.write_bytes(original)
    manifest = folder / "manifest.json"
    manifest.write_bytes(b"PRIVATE")
    check("private-sibling", "INVALID_INPUT")
    manifest.unlink()
    check("private-sibling", "SNAPSHOT_NOT_FOUND")
