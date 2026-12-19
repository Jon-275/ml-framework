"""Offline decision and mapped dataset acceptance tests."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from ml_adapters.predictions import PredictionStore
from ml_adapters.snapshots import SnapshotStore
from ml_delivery.cli import main
from ml_delivery.intake import (
    export_scores,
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


def test_export(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    base = ["--workspace", str(tmp_path)]
    folder = tmp_path / "decisions/renewal-review"
    assert main([*base, "init", "--example", "renewal-review", "--rows", "1500"]) == 0
    assert (
        main(
            [
                *base,
                "freeze-data",
                "--input",
                str(folder / "example.csv"),
                "--mapping",
                str(folder / "fields.json"),
                "--snapshot",
                "train",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                *base,
                "run",
                "--model",
                str(folder / "models/renewal.json"),
                "--policy",
                str(folder / "policies/renewal.json"),
                "--snapshot",
                "train",
                "--run-id",
                "fit",
            ]
        )
        == 0
    )
    output = tmp_path / "out"
    capsys.readouterr()
    assert (
        main(
            [
                *base,
                "export-scores",
                "--decision",
                str(folder),
                "--run-id",
                "fit",
                "--destination",
                str(output),
            ]
        )
        == 0
    )
    summary: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert summary["rows"] == 1500
    assert "0001" in (output / "scores.csv").read_text()
    assert json.loads((output / "manifest.json").read_text()) == summary
    with pytest.raises(FileExistsError):
        export_scores(tmp_path, folder, "fit", output)

    for filename, field, new in (
        ("decision", "decision_id", "another"),
        ("decision", "outcome", "predict the opposite"),
        ("output", "destination", "unknown"),
    ):
        path = folder / f"{filename}.json"
        previous = path.read_bytes()
        path.write_text(json.dumps({**json.loads(previous), field: new}))
        with pytest.raises(ValueError, match="does not match"):
            export_scores(tmp_path, folder, "fit", tmp_path / "changed")
        assert not (tmp_path / "changed").exists()
        path.write_bytes(previous)
    scores = PredictionStore(tmp_path / "analytics.duckdb").read("renewal", "0.1.0", "fit")
    for corrupt in (
        scores.iloc[1:],
        pd.concat([scores, scores.iloc[:1]]),
        scores.assign(row_key="wrong"),
        scores.assign(probability=0.5),
    ):

        def read(*args: object, batch: pd.DataFrame = corrupt) -> pd.DataFrame:
            return batch

        monkeypatch.setattr(PredictionStore, "read", read)
        with pytest.raises(ValueError, match="recorded batch"):
            export_scores(tmp_path, folder, "fit", tmp_path / "bad")
        assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize(
    ("pos", "replacement", "code"),
    [
        (1, "1990-01-01T00:00:00", "invalid_value"),
        (2, "secret-thing", "invalid_value"),
        (2, "5", "total_mismatch"),
        (3, "1990-01-01T00:00:00+01:00", "invalid_time"),
        (5, "1990-01-01T00:00:00Z", "immature_label"),
        (5, "2000-01-01T00:00:00Z", "immature_label"),
    ],
)
def test_reject_invalid_data(tmp_path: Path, pos: int, replacement: str, code: str) -> None:
    folder = tmp_path / "starter"
    init_decision(folder)
    source = folder / "example.csv"
    lines = source.read_text().splitlines()
    fields = lines[1].split(",")
    fields[pos] = replacement
    lines[1] = ",".join(fields)
    source.write_text("\n".join(lines))
    report = inspect_data(source, folder / "fields.json")
    assert code in {i["code"] for i in report["issues"]}
    assert "secret-thing" not in str(report)
    with pytest.raises(ValueError):
        freeze_data(tmp_path, source, folder / "fields.json", "fail")


@pytest.mark.parametrize(
    ("source_index", "late", "phase"),
    [
        (0, "1990-01-08T00:00:00Z", "train"),
        (5, "1990-01-07T00:00:01Z", "train"),
        (6, "1990-01-10T00:00:00Z", "validation"),
        (7, "1990-01-09T00:00:01Z", "validation"),
    ],
)
def test_maturity_at_actual_split(tmp_path: Path, source_index: int, late: str, phase: str) -> None:
    """A mature label today could still be unknown when the next partition began."""
    folder = tmp_path / "starter"
    init_decision(folder)
    mapping = folder / "fields.json"
    source = folder / "example.csv"
    assert inspect_data(source, mapping)["issues"] == []
    header, *lines = source.read_text().splitlines()
    lines[source_index] = lines[source_index].rsplit(",", 1)[0] + "," + late
    source.write_text("\n".join([header, *reversed(lines)]))
    report = inspect_data(source, mapping)
    assert report["rejected_rows"] == 1
    assert report["valid_rows"] == 9
    (issue,) = report["issues"]
    assert issue["field"] == "mature_at"
    assert issue["row"] == 11 - source_index
    assert issue["code"] == f"{phase}_label_too_late"
    with pytest.raises(ValueError):
        freeze_data(tmp_path, source, mapping, "invalid")
    assert not (tmp_path / "snapshots").exists()


def test_unknown_key_is_redacted(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """An unknown field may itself contain source data or credentials."""
    folder = tmp_path / "starter"
    init_decision(folder)
    mapping = folder / "fields.json"
    data = json.loads(mapping.read_bytes())
    data["fields"][0]["PRIVATE-FIELD"] = "PRIVATE-VALUE"
    mapping.write_text(json.dumps(data))
    assert (
        main(
            [
                "--workspace",
                str(tmp_path),
                "--verbose",
                "inspect-data",
                "--mapping",
                str(mapping),
                "--input",
                str(folder / "example.csv"),
            ]
        )
        == 2
    )
    result = capsys.readouterr()
    assert "PRIVATE-" not in result.err + result.out
