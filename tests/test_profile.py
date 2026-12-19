"""Training-only profiles, independent of held-out observations and file order."""

import json
from pathlib import Path

import pytest
from ml_contracts import DatasetSpec
from ml_delivery.cli import main
from ml_delivery.demo import synthetic_dataset
from ml_delivery.intake import freeze_data, init_decision
from ml_framework.data import split_dataset
from ml_framework.profile import training_profile


def test_train_only_after_purge() -> None:
    spec, frame = synthetic_dataset(100)
    config = spec.model_dump()
    config["split"].update(strategy="temporal", label_horizon=3)
    spec = DatasetSpec.model_validate(config)
    split = split_dataset(frame, spec)
    excluded = ~frame.account_id.isin(split.train.account_id)
    report = training_profile(frame, spec, "classification")
    assert report["rows"] == 58 and report["purged"] == 4
    assert report["entities"] == 58 and report["features"]["usage"]["quartiles"][
        1
    ] == pytest.approx(split.train.usage.median())
    assert report["target"]["positives"] == split.train.renewed.sum()
    frame.loc[excluded, "renewed"] = 1 - frame.loc[excluded, "renewed"]
    frame.loc[excluded, "usage"] = 99999.0
    frame.loc[excluded, "segment"] = "secret-identifier"
    assert training_profile(frame.sample(frac=1), spec, "classification") == report


def test_privacy_and_review_flags() -> None:
    spec, frame = synthetic_dataset(50)
    config = spec.model_dump()
    config["columns"][2]["nullable"] = True
    spec = DatasetSpec.model_validate(config)
    frame["segment"] = "private-category"
    frame["usage"] = None
    frame["renewed"] = 1
    report = training_profile(frame, spec, "classification")
    assert "private-category" not in json.dumps(report)
    assert report["features"]["usage"]["missing"] == report["rows"]
    assert report["features"]["usage"]["quartiles"] is None
    assert "constant" in report["features"]["segment"]["flags"]
    assert "only_one_class" in report["blockers"]


def test_cli_profile_is_read_only_and_verifies_snapshot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "input"
    init_decision(folder, 10)
    freeze_data(tmp_path, folder / "example.csv", folder / "fields.json", "trial")
    args = [
        "--workspace",
        str(tmp_path),
        "profile-data",
        "--snapshot",
        "trial",
        "--task",
        "classification",
    ]
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["rows"] == 6 and result["features"]["usage"]["quartiles"] is None
    assert result["target"]["positives"] is None
    assert result["split_digest"]
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    (tmp_path / "snapshots/trial/data.parquet").write_bytes(b"secret-identifier")
    assert main(args) == 2
    captured = capsys.readouterr()
    assert not captured.out and "secret-identifier" not in captured.err


@pytest.mark.parametrize("role", ["primary_key", "time_column", "entity_columns", "late_key"])
def test_profile_rejects_outcome_dependent_membership(role: str) -> None:
    spec, frame = synthetic_dataset(100)
    config = spec.model_dump()
    if role == "time_column":
        config["target"] = "observed_at"
    elif role == "late_key":
        config["columns"][0]["availability"] = "after_outcome"
    else:
        config[role] = ("account_id", "renewed")
    with pytest.raises(ValueError, match="outcome-dependent"):
        training_profile(frame, DatasetSpec.model_validate(config), "classification")


@pytest.mark.parametrize(
    "first,second", [("train", "validation"), ("train", "test"), ("validation", "test")]
)
def test_random_profile_warns_on_shared_entities(first: str, second: str) -> None:
    spec, frame = synthetic_dataset(100)
    config = spec.model_dump()
    config["primary_key"] = ("observed_at",)
    spec = DatasetSpec.model_validate(config)
    split = split_dataset(frame, spec)
    warning = "repeated_entities_in_random_split"
    assert warning not in training_profile(frame, spec, "classification")["warnings"]
    original = getattr(split, first).account_id.iloc[0]
    other = getattr(split, second).account_id.iloc[0]
    frame.loc[frame.account_id == other, "account_id"] = original
    report = training_profile(frame, spec, "classification")
    assert report["entities"] == report["rows"]
    assert warning in report["warnings"]
    assert warning in report["guidance"]
