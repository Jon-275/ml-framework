"""Historical names remain readable without allowing an unsafe runtime."""

import tomllib
from pathlib import Path
from unittest.mock import patch

import pytest
from ml_framework import algorithm_catalog as catalog


@pytest.mark.parametrize(
    ("name", "task", "provider"),
    [
        ("lightgbm.lgbm-classifier", "classification", "lightgbm"),
        ("lightgbm.lgbm-regressor", "regression", "lightgbm"),
        ("catboost.catboost-classifier", "classification", "catboost"),
        ("catboost.catboost-regressor", "regression", "catboost"),
        ("prophet.prophet", "forecasting", "prophet"),
    ],
)
def test_historical_provider(name: str, task: str, provider: str) -> None:
    """A local install must never change the execution policy."""
    assert catalog.canonical_id(name, task) == provider
    assert provider not in catalog.algorithm_ids()
    for spelling in (provider, name):
        with patch("importlib.import_module", side_effect=AssertionError("provider import")):
            with pytest.raises(ValueError, match=f"{provider}.*unavailable"):
                catalog.build_estimator(spelling, task)
            with pytest.raises(ValueError, match=f"{provider}.*unavailable"):
                catalog.library_version(spelling)


def test_locked_provider_closure() -> None:
    """Check all extras, including packages only used by other platforms."""
    lock = tomllib.loads((Path(__file__).parents[1] / "uv.lock").read_text())
    assert not {"pillow", "lightgbm", "catboost", "prophet"} & {
        package["name"] for package in lock["package"]
    }
