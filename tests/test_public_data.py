import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ml_delivery.forecast_demo import synthetic_panel
from ml_delivery.public_data import bank_frame, bike_frame, meter_profiles, prepare_public
from ml_framework.data import split_dataset


def bank_raw() -> pd.DataFrame:
    """Twenty rows shaped like the UCI bank-marketing source."""
    data: dict[str, object] = {
        name: ["unknown"] * 20
        for name in [
            "job",
            "marital",
            "education",
            "default",
            "housing",
            "loan",
            "contact",
            "month",
            "day_of_week",
            "poutcome",
        ]
    }
    data.update(
        {
            name: np.arange(20)
            for name in [
                "age",
                "duration",
                "campaign",
                "pdays",
                "previous",
                "emp.var.rate",
                "cons.price.idx",
                "cons.conf.idx",
                "euribor3m",
                "nr.employed",
            ]
        }
    )
    data["y"] = ["yes", "no"] * 10
    return pd.DataFrame(data)


def bike_raw() -> pd.DataFrame:
    """Twenty hourly rows shaped like the UCI bike-sharing source."""
    data: dict[str, object] = {
        name: np.ones(20, dtype=np.int64)
        for name in [
            "season",
            "yr",
            "mnth",
            "holiday",
            "weekday",
            "workingday",
            "weathersit",
            "temp",
            "atemp",
            "hum",
            "windspeed",
            "casual",
            "registered",
        ]
    }
    data.update(
        instant=np.arange(1, 21), dteday=["2011-01-01"] * 20, hr=np.arange(20), cnt=np.full(20, 2)
    )
    return pd.DataFrame(data)


def test_bank_source_order_and_pre_call_feature_menu() -> None:
    """Bank source order and pre call feature menu."""
    spec, frame = bank_frame(bank_raw())
    assert len(frame) == 20
    assert spec.time_column is None
    assert spec.split.strategy == "ordered"
    assert "duration" not in frame
    assert "campaign" not in spec.features
    assert not any("." in name for name in spec.features)
    split = split_dataset(frame.sample(frac=1, random_state=3), spec)
    assert split.train.source_row.tolist() == list(range(12))
    assert frame.subscribed.tolist() == [1, 0] * 10


def test_bank_rejects_unknown_outcomes() -> None:
    """Bank rejects unknown outcomes."""
    raw = bank_raw()
    raw.loc[0, "y"] = "maybe"
    with pytest.raises(ValueError, match="target"):
        bank_frame(raw)


def test_bike_target_leakage_and_weather_are_excluded() -> None:
    """Bike target leakage and weather are excluded."""
    spec, frame = bike_frame(bike_raw())
    assert not {"casual", "registered", "temp", "atemp", "hum", "windspeed", "weathersit"} & set(
        frame
    )
    assert spec.split.strategy == "temporal"
    assert frame.model_time.iloc[0] == pd.Timestamp("2011-01-01", tz="UTC")
    assert all(
        column.availability == "known_future"
        for column in spec.columns
        if column.name in spec.features
    )
    split = split_dataset(frame, spec)
    assert split.train.model_time.max() < split.validation.model_time.min()


@pytest.mark.parametrize("problem", ["components", "hour", "duplicate"])
def test_bike_rejects_bad_source(problem: str) -> None:
    """Counts that do not add up, an out-of-range hour or a duplicate instant are refused."""
    raw = bike_raw()
    if problem == "components":
        raw.loc[0, "casual"] = 100
    elif problem == "hour":
        raw.loc[0, "hr"] = 24
    else:
        raw.loc[0, "instant"] = raw.instant.iloc[1]
    with pytest.raises(ValueError):
        bike_frame(raw)


def test_profiles_use_only_initial_28_days_and_have_no_labels() -> None:
    """Profiles use only initial 28 days and have no labels."""
    spec, frame = synthetic_panel(3, 1008)
    profile_spec, before = meter_profiles(frame, spec)
    frame.loc[frame.model_time > frame.model_time.unique()[671], "load_kw"] += 1_000_000
    _, after = meter_profiles(frame, spec)
    pd.testing.assert_frame_equal(before, after)
    assert profile_spec.target is None
    assert len(profile_spec.features) == 27
    assert len(before) == 3
    assert np.allclose(before[[f"hour_{hour:02d}" for hour in range(24)]].mean(axis=1), 1)


def test_profiles_require_complete_history() -> None:
    """Profiles require complete history."""
    spec, frame = synthetic_panel(3, 336)
    with pytest.raises(ValueError, match="28 days"):
        meter_profiles(frame, spec)


@pytest.mark.parametrize("dataset", ["bank", "bike"])
def test_public_archive_requires_registered_digest(tmp_path: Path, dataset: str) -> None:
    """An archive whose digest is not the registered one is refused."""
    archive = tmp_path / "fake.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("hour.csv", "x,y\n1,2")
    with pytest.raises(ValueError, match="registered source digest"):
        prepare_public(tmp_path / "workspace", dataset, archive)
