"""Exercise calendar scoring without a public download."""

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from examples import bike_validation as bike
from examples import public_inputs
from ml_contracts import ModelContract
from ml_framework.tabular import RegressionTraining, fit_regression


def hours() -> pd.DataFrame:
    """Ten whitelisted calendar hours in reverse source ID order."""
    return pd.DataFrame(
        [
            dict(
                instant=10 - i,
                dteday=f"2011-01-{i + 1:02}",
                season=1,
                yr=0,
                mnth=1,
                hr=12,
                weekday=i % 7,
                holiday=0,
                workingday=i % 2,
                weathersit=1,
                temp=1,
                atemp=1,
                hum=0,
                windspeed=0,
                casual=count,
                registered=0,
                cnt=count,
            )
            for i, count in enumerate([10, 20] * 3 + [14, 22, 100, 200])
        ]
    )


def test_calendars_share_one_validation_panel() -> None:
    """Reorder source rows, alter reserve labels and verify both training rules by hand."""
    raw = hours()
    with patch.object(bike, "fit_regression", wraps=fit_regression) as fit:
        report = bike.compare(raw, (6, 2, 2))
    assert fit.call_count == 4
    for call in fit.call_args_list:
        assert call.args[1].dataset.features == (
            "season",
            "yr",
            "mnth",
            "hr",
            "holiday",
            "weekday",
            "workingday",
        )
    assert {tuple(call.args[0].rental_count.tail(2)) for call in fit.call_args_list} == {
        (100, 200),
        (101, 201),
    }
    raw.loc[8:, ["cnt", "casual"]] += 10_000
    assert bike.compare(raw.iloc[::-1], (6, 2, 2)) == report
    losses = report["scores"]
    assert losses["median"]["mae"] == 4
    assert losses["calendar"]["mae"] == 3
    assert losses["median"]["bias"] == losses["calendar"]["bias"] == -3
    assert report["primary_gain"] == 3 - losses["ridge"]["mae"]
    assert report["descriptive_only"] is True


@pytest.mark.parametrize("keys", [["a"], ["b", "b"], ["a", "c"], ["a", "b", "c"]])
def test_refuse_unpaired_keys(keys: list[str]) -> None:
    """No missing, repeated, extra or substituted prediction can shrink the panel."""
    with pytest.raises(ValueError, match="keys"):
        bike.align(["a", "b"], pd.DataFrame({"row_key": keys, "prediction": 1.0}))


def test_detect_leaked_fit_even_if_predictions_agree() -> None:
    """Any change to the fitted estimator on reserve mutation invalidates the replay."""

    def leaked(frame: pd.DataFrame, contract: ModelContract) -> RegressionTraining:
        """Simulate accidentally retaining a held-out label."""
        result = fit_regression(frame, contract)
        vars(result.model)["leak"] = frame.rental_count.iloc[-1]
        return result

    with patch.object(bike, "fit_regression", leaked), pytest.raises(ValueError, match="reserved"):
        bike.compare(hours(), (6, 2, 2))


def test_refuse_bad_pin(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A missing or damaged copy stops before any model fitting or partial output."""
    with patch.object(public_inputs, "ROOT", tmp_path), patch.object(bike, "fit_regression") as fit:
        for payload in (None, b"changed"):
            if payload:
                (tmp_path / "hour.csv").write_bytes(payload)
            assert bike.main() == 2
            assert not capsys.readouterr().out
        fit.assert_not_called()


def test_refuse_changed_training_key() -> None:
    """Counts and a stored split ID alone cannot establish training membership."""

    def substitute(frame: pd.DataFrame, contract: ModelContract) -> RegressionTraining:
        """Keep the old split ID while changing one training key."""
        result = fit_regression(frame, contract)
        result.split.train.loc[0, "source_row"] = 999
        return result

    with (
        patch.object(bike, "fit_regression", substitute),
        pytest.raises(ValueError, match="roster"),
    ):
        bike.compare(hours(), (6, 2, 2))


def test_pair_signed_errors_and_keep_negative_predictions() -> None:
    """Reassemble out-of-order scores, then distinguish absolute and signed errors."""
    predicted = bike.align(["a", "b"], pd.DataFrame({"row_key": ["b", "a"], "prediction": [7, -3]}))
    assert bike.errors(predicted, [2, 4]) == {"mae": 4, "bias": -1, "negative_predictions": 1}
    with pytest.raises(ValueError, match="nonfinite"):
        bike.errors([float("nan")], [3])
