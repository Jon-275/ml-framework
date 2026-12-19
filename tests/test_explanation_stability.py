"""Hold calendar keys fixed across all three diagnostic fits."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from examples import explanation_stability as trial
from examples import public_inputs
from ml_contracts import ColumnSpec, DatasetSpec, SplitSpec
from ml_framework.diagnostics import Withheld


def fixture(days: int = 6) -> pd.DataFrame:
    dates = (
        [f"2011-06-{day:02}" for day in range(1, 13)]
        + [f"2011-07-{day:02}" for day in range(1, days + 1)]
        + ["2012-01-01"]
    )
    return pd.DataFrame(
        [
            dict(
                instant=i,
                dteday=day,
                season=2,
                yr=0,
                mnth=int(day[5:7]),
                hr=12,
                holiday=int(i == 12),
                weekday=i % 7,
                workingday=int(i % 2 == 1),
                weathersit=1,
                temp=1,
                atemp=1,
                hum=0,
                windspeed=0,
                casual=i,
                registered=4,
                cnt=i + 4,
            )
            for i, day in enumerate(dates)
        ]
    )


def test_known_split_and_permutation() -> None:
    spec = DatasetSpec(
        dataset_id="signal",
        columns=(
            ColumnSpec(name="id", dtype="integer"),
            ColumnSpec(name="workingday", dtype="float"),
            ColumnSpec(name="y", dtype="float", availability="after_outcome"),
        ),
        features=("workingday",),
        target="y",
        primary_key=("id",),
        split=SplitSpec(strategy="ordered"),
    )
    data = pd.DataFrame({"workingday": [-1.0, -1.0, 1.0, 1.0], "y": [5.0, 5.0, 15.0, 15.0]})
    fits = trial.models(spec, data, np.array([0, 2, 1, 3]))
    row = data.iloc[[-1]][["workingday"]]
    values = trial.changes(fits, row)
    assert not isinstance(values, str)
    assert values == pytest.approx((4 / 9, 16 / 9, 4 / 9, 4.0, 4.0))


def test_calendar_only_and_no_held_out_labels() -> None:
    raw = fixture()
    with patch.object(trial, "models", wraps=trial.models) as spy:
        result = trial.study(raw)
    spec, train, order = spy.call_args.args
    assert set(spec.features) == {"season", "yr", "mnth", "hr", "holiday", "weekday", "workingday"}
    assert list(train.columns) == [*spec.features, "rental_count"]
    assert train.rental_count.tolist() == list(range(4, 16))
    assert order.tolist() == np.random.default_rng(42).permutation(12).tolist()
    raw.loc[12:, ["cnt", "casual"]] += 999
    assert trial.study(raw.iloc[::-1]) == result
    assert (result["train_hours"], result["unused_hours"], result["missing_noons"]) == (12, 1, 25)
    assert result["all"]["hours"] == result["all"]["dates"] == 6
    assert result["holiday"] == dict(hours=1, dates=1, withheld={}, reason="low_support")
    assert "means" in result["all"]
    assert result["causal_claim"] is False and result["authorized"] is False


@pytest.mark.parametrize("days", [0, 4, 5])
def test_boundary(days: int) -> None:
    result = trial.study(fixture(days))
    assert ("means" in result["all"]) == (days == 5)


def test_no_partial_summary() -> None:
    with patch.object(trial, "explain", return_value=Withheld("invalid_row")):
        failed = trial.study(fixture())["all"]
    assert failed == dict(hours=6, dates=6, withheld={"invalid_row": 6}, reason="incomplete")


def test_bad_source_and_private_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "data"
    root.mkdir()
    link = tmp_path / "linked"
    link.symlink_to(root)
    with (
        patch.object(public_inputs, "ROOT", link),
        patch.object(public_inputs, "pinned", side_effect=AssertionError),
    ):
        assert trial.main() == 2
    with patch.object(public_inputs, "ROOT", root):
        (root / "hour.csv").write_bytes(b"x" * 1156736)
        assert trial.main() == 2
    with patch.object(public_inputs, "hourly", side_effect=RuntimeError("PRIVATE")):
        assert trial.main() == 2
    out, err = capsys.readouterr()
    assert out == "" and "PRIVATE" not in err
    with (
        patch.object(public_inputs, "hourly", return_value=fixture().to_csv(index=False).encode()),
        patch.object(public_inputs, "bikes", return_value={}),
    ):
        assert trial.main() == 0
    assert json.loads(capsys.readouterr().out) == trial.study(fixture())


def test_invalid_keys_and_header() -> None:
    raw = fixture()
    for bad in (raw.drop(columns=["hr"]), raw.assign(dteday="2011-06-01")):
        with patch.object(trial, "models", side_effect=AssertionError), pytest.raises(ValueError):
            trial.study(bad)


def test_off_hour_exclusion_and_working_subset() -> None:
    raw = fixture(10)
    result = trial.study(raw)
    extra = raw.iloc[[13]].assign(instant=900, hr=13)
    changed = trial.study(pd.concat([raw, extra], ignore_index=True))
    assert changed == {**result, "unused_hours": 2}
    assert result["working"]["hours"] == result["working"]["dates"] == 5
    assert "means" in result["working"]


def test_partial_group_withholds_all_means() -> None:
    values = (1.0, 2.0, 3.0, 4.0, 5.0)
    with patch.object(trial, "changes", side_effect=["invalid_row", *([values] * 5)]):
        summary = trial.study(fixture())["all"]
    assert summary == dict(hours=6, dates=6, withheld={"invalid_row": 1}, reason="incomplete")
