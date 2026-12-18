"""Forecasting algorithms are in the one algorithm catalog (ML-12).

Forecasters used to have their own id scheme. The contracts, the forecast
adapter, the GTM demand forecast and the Prophet registration wrote
``statsforecast.autoets``, ``native.seasonal-naive``, ``mlforecast.random-forest``
and ``prophet.prophet``; the ``ml-delivery`` CLI and demos took ``autoets``,
``seasonal-naive`` and ``mlforecast-random-forest`` and mapped them through a
private table. No forecaster had a catalog entry, so none declared whether it
is tuned.

Now :mod:`ml_framework.algorithm_catalog` lists them under the same id rules as
every other task (lower-case words joined by hyphens). The dotted ids are
aliases that are read forever and never written, every forecaster states
explicitly that it is not tuned and why, and the factories resolve ids through
the catalog. These tests fail if a committed contract stops loading, if a
factory keeps its own forecasting list, or if a forecaster loses its
declaration.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path

import pandas as pd
import pytest
from ml_contracts import AlgorithmSpec, ForecastSpec, ModelContract
from ml_delivery.forecast_demo import (
    forecast_algorithm,
    forecast_model,
    panel_spec,
    synthetic_panel,
)
from ml_framework import algorithm_catalog as catalog
from ml_framework.forecast_models import (
    FORECASTER_ALGORITHMS,
    LibraryForecaster,
    SeasonalForecaster,
    make_forecaster,
)
from ml_framework.forecasting import panel_from_dataset

REPO = Path(__file__).resolve().parents[1]

FORECASTING_IDS = (
    "naive",
    "seasonal-naive",
    "autoets",
    "autoarima",
    "mlforecast-random-forest",
    "prophet",
)
# Every dotted id a committed contract or an earlier release wrote, and its id now.
DOTTED_IDS = {
    "native.naive": "naive",
    "native.seasonal-naive": "seasonal-naive",
    "statsforecast.autoets": "autoets",
    "statsforecast.autoarima": "autoarima",
    "mlforecast.random-forest": "mlforecast-random-forest",
    "prophet.prophet": "prophet",
}
# Every committed model contract: the models/ runs (``"kind": "model"``) and the example.
COMMITTED_CONTRACTS = sorted(
    [
        *(
            path
            for path in (REPO / "models").glob("*/*.json")
            if json.loads(path.read_text(encoding="utf-8")).get("kind") == "model"
        ),
        REPO / "examples/contracts/electricity-model.json",
    ]
)


def _forecast() -> ForecastSpec:
    """A small hourly forecast contract with a daily season."""
    return ForecastSpec(
        series_column="series_id",
        time_column="model_time",
        target="load_kw",
        frequency="hourly",
        horizon=24,
        seasonal_periods=(24,),
        backtest_windows=2,
    )


def _spec(algorithm_id: str) -> AlgorithmSpec:
    """A forecasting contract for ``algorithm_id`` at the installed library version."""
    canonical = catalog.canonical_id(algorithm_id, "forecasting")
    assert canonical is not None, algorithm_id
    return AlgorithmSpec(
        algorithm_id=algorithm_id,
        implementation_version=catalog.library_version(canonical),
        task="forecasting",
        capabilities=("forecast",),
    )


def test_the_catalog_lists_every_forecaster_under_one_id_scheme() -> None:
    """Forecasting ids are catalog ids: hyphenated, unique, in catalog order."""
    assert catalog.algorithm_ids("forecasting") == FORECASTING_IDS
    for algorithm_id in FORECASTING_IDS:
        assert catalog.get(algorithm_id).tasks == ("forecasting",)
        assert "." not in algorithm_id and "_" not in algorithm_id
        assert catalog.resolve(algorithm_id) == (catalog.get(algorithm_id), "forecasting")


@pytest.mark.parametrize(("dotted", "canonical"), sorted(DOTTED_IDS.items()))
def test_dotted_ids_are_read_as_aliases_and_never_mean_another_task(
    dotted: str, canonical: str
) -> None:
    """``statsforecast.autoets`` reads as ``autoets``; it names forecasting only."""
    assert catalog.canonical_id(dotted) == canonical
    assert catalog.canonical_id(dotted, "forecasting") == canonical
    assert catalog.implied_task(dotted) == "forecasting"
    for task in catalog.TABULAR_TASKS:
        assert catalog.canonical_id(dotted, task) is None


def test_tabular_and_forecasting_ids_do_not_cross_tasks() -> None:
    """A forecaster id is not a tabular id and a tabular id is not a forecaster."""
    assert catalog.canonical_id("autoets", "regression") is None
    assert catalog.canonical_id("random-forest", "forecasting") is None
    with pytest.raises(ValueError, match="unknown forecasting algorithm 'random-forest'"):
        catalog.resolve("random-forest", "forecasting")


@pytest.mark.parametrize("algorithm_id", FORECASTING_IDS)
def test_every_forecaster_declares_that_it_is_not_tuned(algorithm_id: str) -> None:
    """No tuner searches a forecaster; each entry says so and why, explicitly."""
    tuning = catalog.tuning(algorithm_id, "forecasting")
    assert isinstance(tuning, catalog.NotTuned)
    assert len(tuning.reason) > 20
    with pytest.raises(catalog.NotTunedError, match=algorithm_id) as raised:
        catalog.search_space(algorithm_id, "forecasting")
    assert tuning.reason in str(raised.value)


def test_every_tabular_entry_is_tuned() -> None:
    """The declaration is explicit per task: tabular entries keep their spaces."""
    for algorithm in catalog.ALGORITHMS:
        for task in algorithm.tasks:
            tuned = catalog.tuning(algorithm.id, task)
            assert isinstance(tuned, catalog.SearchSpace) == (task in catalog.TABULAR_TASKS)


def test_an_entry_must_declare_tuning_for_each_task() -> None:
    """A missing declaration or an empty reason is refused at definition time."""
    with pytest.raises(ValueError, match="must cover exactly"):
        catalog.Algorithm(
            id="x",
            library="x",
            module="x",
            distributions=("x",),
            estimators={"forecasting": "x:X"},
            summary="x",
            search_spaces={},
        )
    with pytest.raises(ValueError, match="reason"):
        catalog.NotTuned("  ")


def test_tuned_pairs_exclude_untuned_forecasters() -> None:
    """``tuned_pairs`` is every (id, task) that has a search space, and only those."""
    pairs = catalog.tuned_pairs()
    assert all(task in catalog.TABULAR_TASKS for _, task in pairs)
    assert ("random-forest", "regression") in pairs
    assert not [p for p in pairs if p[0] in FORECASTING_IDS]


def test_forecast_adapter_builds_exactly_the_catalog_forecasters() -> None:
    """``make_forecaster`` keeps no id list of its own; its error routes Prophet elsewhere."""
    assert FORECASTER_ALGORITHMS == tuple(i for i in FORECASTING_IDS if i != "prophet")
    for algorithm_id in FORECASTER_ALGORITHMS:
        assert catalog.canonical_id(algorithm_id, "forecasting") == algorithm_id
    with pytest.raises(ValueError, match="prophet.*model_registry.make_model"):
        make_forecaster(_spec("prophet"), _forecast())


@pytest.mark.parametrize(
    ("dotted", "canonical"),
    sorted((d, c) for d, c in DOTTED_IDS.items() if c != "prophet"),
)
def test_old_and_new_spellings_build_the_same_forecaster(dotted: str, canonical: str) -> None:
    """An id and its alias build the same adapter and the same forecasts.

    Prophet is the registry's; its alias is tested below.
    """
    old, new = (
        make_forecaster(_spec(dotted), _forecast()),
        make_forecaster(_spec(canonical), _forecast()),
    )
    assert type(old) is type(new)
    expected = SeasonalForecaster if canonical in ("naive", "seasonal-naive") else LibraryForecaster
    assert isinstance(new, expected)
    if isinstance(old, LibraryForecaster) and isinstance(new, LibraryForecaster):
        assert old.algorithm_id == new.algorithm_id == canonical
    # Same forecasts: both spellings fitted on one panel predict identically.
    spec, frame = synthetic_panel(2, 336)
    panel = panel_from_dataset(frame, spec, _forecast())
    old.fit(panel)
    new.fit(panel)
    pd.testing.assert_frame_equal(old.predict(24), new.predict(24), check_exact=True)
    assert old.fit_warnings == new.fit_warnings


def test_unknown_forecasting_ids_are_refused_not_guessed() -> None:
    """A made-up or tabular id never reaches a forecasting engine."""
    for name in ("ets", "statsforecast.ets", "random-forest", "auto-ets"):
        spec = AlgorithmSpec(
            algorithm_id=name,
            implementation_version="1",
            task="forecasting",
            capabilities=("forecast",),
        )
        with pytest.raises(ValueError, match="unknown forecasting algorithm"):
            make_forecaster(spec, _forecast())


def test_the_version_check_uses_the_catalog_distribution() -> None:
    """A recorded version that differs from the installed library is refused."""
    spec = AlgorithmSpec(
        algorithm_id="autoets",
        implementation_version="0.0.0",
        task="forecasting",
        capabilities=("forecast",),
    )
    with pytest.raises(ValueError, match="implementation version"):
        make_forecaster(spec, _forecast())


@pytest.mark.parametrize("path", COMMITTED_CONTRACTS, ids=lambda p: p.parent.name + "/" + p.name)
def test_every_committed_contract_still_loads(path: Path) -> None:
    """Each committed model contract loads unchanged and its id resolves for its task."""
    assert len(COMMITTED_CONTRACTS) >= 13, "the committed contracts were not found"
    contract = ModelContract.model_validate_json(path.read_text(encoding="utf-8"))
    algorithm = contract.algorithm
    canonical = catalog.canonical_id(algorithm.algorithm_id, algorithm.task)
    assert canonical is not None, (path, algorithm.algorithm_id)
    if algorithm.task != "forecasting":
        # The contract factories build every tabular (id, task) from its declared defaults.
        assert catalog.defaults(algorithm.algorithm_id, algorithm.task) is not None
        return
    assert contract.forecast is not None
    installed = catalog.library_version(canonical)
    if algorithm.implementation_version != installed:
        # The example contract records no version; it still resolves above.
        assert algorithm.implementation_version == "unresolved", path
        return
    built = make_forecaster(algorithm, contract.forecast)
    assert isinstance(built, LibraryForecaster)
    assert built.algorithm_id == canonical
    # The committed spelling and the canonical id forecast identically.
    renamed = make_forecaster(
        algorithm.model_copy(update={"algorithm_id": canonical}), contract.forecast
    )
    spec, frame = synthetic_panel(2, 336)
    panel = panel_from_dataset(frame, spec, contract.forecast)
    built.fit(panel)
    renamed.fit(panel)
    horizon = contract.forecast.horizon
    pd.testing.assert_frame_equal(built.predict(horizon), renamed.predict(horizon))


def test_demos_write_canonical_ids() -> None:
    """New contracts carry the canonical id; old spellings are accepted as input."""
    for name in FORECASTER_ALGORITHMS:
        spec = forecast_algorithm(name)
        assert spec.algorithm_id == name
        assert spec.implementation_version == catalog.library_version(name)
    assert forecast_algorithm("statsforecast.autoets").algorithm_id == "autoets"
    assert forecast_model(panel_spec(), "mlforecast-random-forest").algorithm.algorithm_id == (
        "mlforecast-random-forest"
    )
    with pytest.raises(ValueError, match="prophet cannot be run by ml-delivery"):
        forecast_algorithm("prophet")


def test_cli_offers_the_catalog_forecasters() -> None:
    """``ml-delivery forecast-demo --algorithms`` choices are the adapter's catalog ids."""
    from ml_delivery.cli import build_parser

    parser = build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    command: argparse.ArgumentParser = sub.choices["forecast-demo"]
    option = next(a for a in command._actions if a.dest == "algorithms")
    assert tuple(option.choices or ()) == FORECASTER_ALGORITHMS


def test_prophet_builds_under_its_catalog_id_and_old_spelling() -> None:
    """``prophet`` and ``prophet.prophet`` build the same Prophet from the catalog defaults."""
    importlib.metadata.version("prophet")
    new = catalog.build_estimator("prophet", "forecasting")
    old = catalog.build_estimator("prophet.prophet", "forecasting")
    expected = catalog.get("prophet").estimators["forecasting"].split(":")[1]
    assert type(new).__name__ == type(old).__name__ == expected
    assert (new.changepoint_prior_scale, new.yearly_seasonality) == (
        old.changepoint_prior_scale,
        old.yearly_seasonality,
    )
