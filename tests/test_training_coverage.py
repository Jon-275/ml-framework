"""Training coverage reconciles every visible cell without displaying small populations."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest
from ml_adapters import FileSource, SnapshotStore
from ml_contracts import ColumnSpec, DatasetSpec, SplitSpec
from ml_delivery.cli import main
from ml_framework.profile import training_profile

PANEL = DatasetSpec(
    dataset_id="panel",
    columns=(
        ColumnSpec(name="id", dtype="integer"),
        ColumnSpec(name="region", dtype="string"),
        ColumnSpec(name="stamp", dtype="datetime"),
        ColumnSpec(name="segment", dtype="string", nullable=True),
        ColumnSpec(name="flag", dtype="boolean"),
        ColumnSpec(name="planned", dtype="string", availability="known_future"),
        ColumnSpec(name="amount", dtype="integer"),
        ColumnSpec(name="other", dtype="string"),
        ColumnSpec(name="outcome", dtype="integer", availability="after_outcome"),
    ),
    primary_key=("region", "id", "stamp"),
    entity_columns=("region", "id"),
    time_column="stamp",
    features=("segment", "flag", "amount", "planned"),
    target="outcome",
    split=SplitSpec(strategy="temporal", label_horizon=2),
)


def panel(sizes: list[int]) -> pd.DataFrame:
    rows = [
        (
            i // 2,
            "PRIVATE-" + str(i % 2),
            month,
            "PRIVATE-Z" if (i + j) % 2 == 0 else "PRIVATE-A",
            (i + j) % 2 == 0,
            "PRIVATE-future",
            i + j,
            "PRIVATE-other",
            (i + j) % 2,
        )
        for j, month in enumerate(
            pd.date_range("2024-01-01", periods=len(sizes), freq="MS", tz="UTC")
        )
        for i in range(sizes[j])
    ]
    return pd.DataFrame(rows, columns=[c.name for c in PANEL.columns])


def profile(
    frame: pd.DataFrame, name: str = "segment", spec: DatasetSpec = PANEL
) -> dict[str, Any]:
    return training_profile(frame, spec, "classification", group_by=name)


def test_two_purge_gaps_and_held_out_mutations() -> None:
    frame = panel(list(range(10, 20)))
    report = profile(frame)
    assert [report[k] for k in ("rows", "validation", "audit", "purged")] == [60, 16, 37, 32]
    cov = report["coverage"]
    assert cov["input_rows"] == 145 and cov["withheld"] == 0
    assert cov["months"]["cells"] == [
        {"month": f"2024-{i:02d}", "rows": 9 + i, "support": 9 + i} for i in range(1, 6)
    ]
    assert cov["groups"]["cells"] == [
        {"group": 1, "rows": 29, "support": 13},
        {"group": 2, "rows": 31, "support": 14},
    ]
    assert "PRIVATE" not in json.dumps(report)
    for months in ([6, 8], [7], [9, 10]):
        mask = frame.stamp.dt.month.isin(months)
        frame.loc[mask, "outcome"] = frame.loc[mask, "outcome"].iloc[::-1].to_numpy()
        frame.loc[mask, "segment"] = "PRIVATE-never-in-training"
        frame.loc[mask, "amount"] = 987654
        assert profile(frame.iloc[::-1]) == report
    frame.loc[0, "segment"] = "PRIVATE-A"
    assert profile(frame)["coverage"] != cov
    plain = training_profile(frame, PANEL, "classification")
    grouped = profile(frame)
    assert plain.pop("coverage")["groups"] == {"status": "not_requested"}
    grouped.pop("coverage")
    assert grouped == plain


@pytest.mark.parametrize("n", [9, 10])
def test_no_subtraction_from_group_or_month_totals(n: int) -> None:
    frame = panel([20] * 10)
    frame["segment"] = ["PRIVATE-Z" if i % 20 < n else "PRIVATE-A" for i in range(len(frame))]
    cov = profile(frame)["coverage"]
    assert cov["months"]["status"] == "shown"
    if n == 9:
        assert cov["withheld"] == 1 and cov["groups"]["reason"] == "low_support"
        assert set(cov["groups"]) == {"status", "reason", "action"}
        assert "10 training entities" in cov["groups"]["action"]
    else:
        assert cov["groups"]["cells"] == [
            {"group": 1, "rows": 50, "support": 10},
            {"group": 2, "rows": 50, "support": 10},
        ]
    frame = panel([n] + [20] * 9)
    report = profile(frame, "flag")["coverage"]
    assert report["months"]["status"] == ("withheld" if n == 9 else "shown")
    assert ("cells" in report["months"]) == (n == 10)
    assert report["groups"]["status"] == "shown"


def ordered(rows: int) -> tuple[DatasetSpec, pd.DataFrame]:
    spec = DatasetSpec(
        dataset_id="observations",
        columns=(
            ColumnSpec(name="seq", dtype="integer"),
            ColumnSpec(name="label", dtype="string", nullable=True),
            ColumnSpec(name="time", dtype="datetime", nullable=True),
        ),
        features=("label",),
        primary_key=("seq",),
        time_column="time",
        split=SplitSpec(strategy="ordered"),
    )
    return spec, pd.DataFrame(
        dict(seq=range(rows), label=["PRIVATE-Z"] * rows, time=["2024-03-01T00:15:00+01:00"] * rows)
    )


def test_utc_month_missing_values_and_local_group_numbers() -> None:
    spec, frame = ordered(100)
    frame.loc[:9, ["time", "label"]] = None
    frame.loc[10:29, "time"] = "2024-02-29T23:30:00-01:00"
    frame.loc[40:59, "label"] = "missing"
    cov = training_profile(frame.iloc[::-1], spec, "clustering", group_by="label")["coverage"]
    assert cov["groups"]["cells"] == [
        {"group": None, "rows": 10, "support": 10},
        {"group": 1, "rows": 30, "support": 30},
        {"group": 2, "rows": 20, "support": 20},
    ]
    assert cov["months"]["cells"] == [
        {"month": "2024-02", "rows": 30, "support": 30},
        {"month": "2024-03", "rows": 20, "support": 20},
        {"month": None, "rows": 10, "support": 10},
    ]
    frame.loc[9, "label"] = "missing"
    hidden = training_profile(frame, spec, "clustering", group_by="label")["coverage"]
    assert hidden["groups"]["reason"] == "low_support"
    assert "10 training rows" in hidden["groups"]["action"]
    assert hidden["months"] == cov["months"]
    no_time = spec.model_copy(update={"time_column": None})
    assert training_profile(frame, no_time, "clustering")["coverage"]["months"] == {
        "status": "unavailable"
    }


@pytest.mark.parametrize("excess", [0, 1])
def test_large_dimensions_are_withheld_in_full(excess: int) -> None:
    spec, frame = ordered(2100)
    months = pd.date_range("2000-01-01", periods=120 + excess, freq="MS", tz="UTC")
    frame["time"] = [months[i % len(months)] for i in range(len(frame))]
    frame["label"] = [f"PRIVATE-{i % (50 + excess)}" for i in range(len(frame))]
    cov = training_profile(frame, spec, "clustering", group_by="label")["coverage"]
    assert cov["withheld"] == 2 * excess
    for name, limit in (("months", 120), ("groups", 50)):
        if excess:
            assert cov[name]["reason"] == "too_many_cells" and "cells" not in cov[name]
        else:
            assert len(cov[name]["cells"]) == limit
            assert sum(c["rows"] for c in cov[name]["cells"]) == 1260


@pytest.mark.parametrize(
    "name", ["id", "stamp", "region", "outcome", "other", "amount", "planned", "PRIVATE"]
)
def test_unsafe_dimensions_fail_without_echo(name: str) -> None:
    with pytest.raises(ValueError, match="feature") as error:
        profile(panel([20] * 10), name)
    assert "PRIVATE" not in str(error.value)


@pytest.mark.parametrize("strategy", ["random", "entity"])
def test_membership_and_counts_follow_existing_split(strategy: str) -> None:
    spec = PANEL.model_copy(update={"split": SplitSpec.model_validate({"strategy": strategy})})
    frame = panel([100] * 10)
    result = profile(frame, "flag", spec)
    cov = result["coverage"]
    assert result["purged"] == 0 and cov["input_rows"] == 1000
    assert result["rows"] == 600
    for axis in ("months", "groups"):
        assert sum(cell["rows"] for cell in cov[axis]["cells"]) == 600
    assert result == profile(frame.iloc[::-1], "flag", spec)


def test_cli_is_read_only_even_after_a_failed_request(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv = tmp_path / "PRIVATE.csv"
    panel([20] * 10).to_csv(csv, index=False)
    store = SnapshotStore(tmp_path / "snapshots")
    store.freeze(
        FileSource(csv),
        PANEL,
        "trial",
        source_version="v1",
        preparation_revision="test",
        as_of=datetime(2025, 1, 1, tzinfo=UTC),
    )
    path = store.root / "trial/data.parquet"

    def saved() -> dict[Path, bytes]:
        return {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    before = saved()
    args = [
        "--workspace",
        str(tmp_path),
        "--verbose",
        "profile-data",
        "--task",
        "classification",
        "--snapshot",
        "trial",
        "--group-by",
    ]

    def run(name: str, code: int) -> dict[str, Any]:
        assert main([*args, name]) == code
        out, err = capsys.readouterr()
        assert "PRIVATE" not in out + err and "Traceback" not in out + err
        assert (not out and len(err.splitlines()) == 1) if code else (not err and out)
        result = json.loads(out or err)
        assert isinstance(result, dict)
        return result

    assert main([*args, "PRIVATE", "--group-by", "segment"]) == 2
    out, err = capsys.readouterr()
    assert not out and "PRIVATE" not in err and json.loads(err)["code"] == "INVALID_INPUT"
    success = run("segment", 0)
    assert success == profile(panel([20] * 10))
    assert "feature" in run("PRIVATE", 2)["message"]
    with patch("ml_framework.profile.training_coverage", side_effect=KeyError("PRIVATE")):
        assert run("segment", 2)["code"] == "INTERNAL_ERROR"
    assert saved() == before
    path.write_bytes(b"PRIVATE")
    assert run("segment", 2)["code"] == "INVALID_INPUT"
    assert path.read_bytes() == b"PRIVATE"
    path.write_bytes(before[path])
    assert run("segment", 0) == success and saved() == before


@pytest.mark.parametrize("key", ["primary", "entity"])
def test_string_keys_are_excluded_even_if_used_as_features(key: str) -> None:
    config = PANEL.model_dump()
    config["features"] = (*PANEL.features, "region")
    if key == "primary":
        config["entity_columns"] = ("id",)
    else:
        config["primary_key"] = ("id", "stamp", "other")
    spec = DatasetSpec.model_validate(config)
    frame = panel([20] * 10)
    frame["other"] = [str(i) for i in range(len(frame))]
    with pytest.raises(ValueError, match="feature"):
        profile(frame, "region", spec)


def test_withholding_one_table_cannot_reveal_its_complement() -> None:
    frame = panel([9] + [20] * 9)
    frame["segment"] = "PRIVATE-large"
    frame.loc[0, "segment"] = "PRIVATE-small"
    report = profile(frame)
    cov = report["coverage"]
    assert cov["withheld"] == 2 and report["issue_counts"]["withheld"] == 0
    for axis in ("months", "groups"):
        assert cov[axis]["status"] == "withheld" and "cells" not in cov[axis]
    assert "2024-" not in json.dumps(cov) and "PRIVATE" not in json.dumps(cov)
