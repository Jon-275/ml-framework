"""Task-specific multiple-series forecasters; no classifier-shaped methods.

Forecasting ids are :mod:`ml_framework.algorithm_catalog` ids
(``seasonal-naive``, ``autoets``...). :func:`make_forecaster` resolves the id a
contract carries through the catalog, so the dotted ids earlier contracts wrote
(``statsforecast.autoets``) build the same forecaster, and checks the recorded
implementation version against the catalog's distribution for that id.
:func:`alias_warning` is the deprecation note a runner reports for such an id.
"""

from __future__ import annotations

import json
import warnings
from typing import Annotated, Any, Literal, Protocol, Self

import numpy as np
import pandas as pd
from ml_contracts import AlgorithmSpec, Contract, ForecastSpec
from ml_contracts.cli_convention import make_envelope
from ml_contracts.errors import ErrorEnvelope
from pydantic import Field, model_validator

from . import algorithm_catalog
from .threads import single_threaded

FREQUENCIES = {"hourly": "h", "daily": "D", "weekly": "7D", "monthly": "MS"}

#: Catalog forecasting ids this adapter builds, in catalog order. Prophet is
#: built by :func:`ml_framework.algorithm_catalog.build_estimator`, not here.
FORECASTER_ALGORITHMS: tuple[str, ...] = tuple(
    i for i in algorithm_catalog.algorithm_ids("forecasting") if i != "prophet"
)
_STATSFORECAST = frozenset({"autoets", "autoarima"})
_SEASONAL = frozenset({"naive", "seasonal-naive"})
#: Where a model contract names its forecaster.
ALGORITHM_FIELD = "algorithm.algorithm_id"
#: How to build Prophet, which this adapter (and so ``ml-delivery``) does not.
_PROPHET_ROUTE = (
    "prophet is available only from Python, through the model registry: "
    "ml_framework.model_registry.make_model(spec, dataset)"
)


def _choices(conjunction: str = "") -> str:
    """The forecasters this adapter builds, listed for a message (``a, b or c``)."""
    if not conjunction:
        return ", ".join(FORECASTER_ALGORITHMS)
    *rest, last = FORECASTER_ALGORITHMS
    return f"{', '.join(rest)} {conjunction} {last}"


class UnknownForecasterError(ValueError):
    """A contract names a forecaster this adapter does not build.

    The message offers only the forecasters that do run here. The error carries
    its own :class:`~ml_contracts.errors.ErrorEnvelope` (``INVALID_INPUT``,
    field :data:`ALGORITHM_FIELD`), so a CLI reports it with exit code 2.
    """

    def __init__(self, message: str) -> None:
        """Create the error with ``message``, which names only catalog ids."""
        super().__init__(message)
        self.message = message
        self.field = ALGORITHM_FIELD

    @property
    def envelope(self) -> ErrorEnvelope:
        """The error as an ``INVALID_INPUT`` envelope naming the algorithm field."""
        return make_envelope("INVALID_INPUT", self.message, self.field)


def forecaster_id(name: str) -> str:
    """The catalog id of the forecaster ``name`` (an id or an old spelling) means.

    Raises:
        UnknownForecasterError: ``name`` is not a forecasting id or old spelling
            in the catalog, or it is Prophet, which the model registry builds.
    """
    algorithm_id = algorithm_catalog.canonical_id(name, "forecasting")
    if algorithm_id == "prophet":
        raise UnknownForecasterError(
            "prophet cannot be run by ml-delivery forecast-run or forecast-demo; use "
            f"{_choices('or')} ({_PROPHET_ROUTE})"
        )
    if algorithm_id == TRAILING_MEAN.id and algorithm_catalog.get(algorithm_id) is TRAILING_MEAN:
        return algorithm_id
    if algorithm_id is None or algorithm_id not in FORECASTER_ALGORITHMS:
        raise UnknownForecasterError(
            f"unknown forecasting algorithm {name!r}; choose one of: {_choices()} "
            f"({_PROPHET_ROUTE})"
        )
    return algorithm_id


def alias_warning(name: str) -> str | None:
    """The deprecation note for an old spelling of a forecaster id, else ``None``.

    An old spelling still builds the same forecaster, but a contract digest is
    taken over the contract as written, so it differs from the same model under
    the catalog id. ``None`` for a catalog id, or for a name the catalog does
    not know (which :func:`forecaster_id` refuses).
    """
    algorithm_id = algorithm_catalog.canonical_id(name, "forecasting")
    if algorithm_id is None or algorithm_id == name:
        return None
    return (
        f'algorithm_id "{name}" is a deprecated alias of "{algorithm_id}"; it still loads, '
        f'but its contract digest differs from the same model under "{algorithm_id}". '
        f'In new contracts, write "{algorithm_id}".'
    )


class Forecaster(Protocol):
    """Fit one training panel and return predictions on the requested horizon."""

    fit_warnings: tuple[str, ...]

    def fit(self, training: pd.DataFrame) -> None:
        """Fit on the training history available at the current origin."""
        ...

    def predict(self, horizon: int) -> pd.DataFrame:
        """Return a forecast for each series and step through the requested horizon."""
        ...


TRAILING_MEAN = algorithm_catalog.Algorithm(
    id="trailing-mean",
    library="ml-framework",
    module="ml_framework",
    distributions=("ml-framework",),
    estimators={"forecasting": "ml_framework.forecast_models:TrailingMean"},
    aliases={"native.trailing-mean": "forecasting"},
    summary="Repeat the latest complete window mean",
    search_spaces={"forecasting": algorithm_catalog.NotTuned("Fixed observation window.")},
)


class TrailingParameters(Contract):
    """Window size in observations per series."""

    window: Annotated[int, Field(ge=1)]


class TrailingMean:
    """Fit a balanced panel at one origin with no future regressors."""

    def __init__(self, frequency: str, window: int):
        """Store cadence and a verified fixed window."""
        self.frequency = frequency
        self.window = TrailingParameters(window=window).window
        self.fit_warnings: tuple[str, ...] = ()
        self._means: dict[str, float] = {}
        self._origin: pd.Timestamp | None = None

    def fit(self, training: pd.DataFrame) -> None:
        """Refuse gaps, mismatched rosters and repeated observations."""
        self._origin = None
        self._means = {}
        columns = ["unique_id", "ds", "y"]
        if sorted(training.columns) != sorted(columns) or training.isna().any().any():
            raise ValueError("Expected only complete series, time and observation columns.")
        if training.empty or not pd.api.types.is_datetime64_any_dtype(training.ds):
            raise ValueError("Missing or invalid time grid.")
        ordered = training.sort_values("ds")
        times = pd.DatetimeIndex(ordered.ds.unique())
        if len(times) < self.window or not times.equals(
            pd.date_range(times[0], periods=len(times), freq=self.frequency)
        ):
            raise ValueError("Insufficient or irregular history.")
        if not pd.api.types.is_numeric_dtype(training.y) or not np.isfinite(training.y).all():
            raise ValueError("Expected finite numeric observations.")
        means: dict[str, float] = {}
        for name, series in ordered.groupby("unique_id", sort=True):
            if str(name) in means or not pd.DatetimeIndex(series.ds).equals(times):
                raise ValueError("Mismatched series roster.")
            value = float(series.y.iloc[-self.window :].mean())
            if not np.isfinite(value):
                raise ValueError("Nonfinite forecast.")
            means[str(name)] = value
        self._means = means
        self._origin = times[-1]

    def predict(self, horizon: int) -> pd.DataFrame:
        """Return one keyed row per series and future lead."""
        if self._origin is None or type(horizon) is not int or horizon < 1:
            raise ValueError("Fit a complete history and request a positive horizon.")
        leads = pd.date_range(self._origin, periods=horizon + 1, freq=self.frequency)[1:]
        return pd.concat(
            [
                pd.DataFrame({"unique_id": name, "ds": leads, "prediction": value})
                for name, value in self._means.items()
            ],
            ignore_index=True,
        )


class SeasonalParameters(Contract):
    season_length: Annotated[int, Field(ge=1)] | None = None


class ETSParameters(Contract):
    model: Literal["ZZZ", "AAA", "AAN"] = "ZZZ"


class ARIMAParameters(Contract):
    max_p: Annotated[int, Field(ge=0, le=3)] = 2
    max_q: Annotated[int, Field(ge=0, le=3)] = 2
    max_P: Annotated[int, Field(ge=0, le=1)] = 1
    max_Q: Annotated[int, Field(ge=0, le=1)] = 1
    max_order: Annotated[int, Field(ge=1, le=6)] = 4
    nmodels: Annotated[int, Field(ge=1, le=24)] = 12


class MLParameters(Contract):
    lags: tuple[Annotated[int, Field(ge=1, le=672)], ...] = (1, 24, 168)
    n_estimators: Annotated[int, Field(ge=1, le=100)] = 32
    max_depth: Annotated[int, Field(ge=1, le=16)] = 10
    random_state: int = 42

    @model_validator(mode="after")
    def unique_lags(self) -> Self:
        if not self.lags or len(self.lags) != len(set(self.lags)):
            raise ValueError("lags must be nonempty and unique")
        return self


class SeasonalForecaster:
    def __init__(self, frequency: str, season: int):
        self.frequency = frequency
        self.season = season
        self._history: pd.DataFrame | None = None
        self.fit_warnings: tuple[str, ...] = ()

    def fit(self, training: pd.DataFrame) -> None:
        if training.groupby("unique_id").size().min() < self.season:
            raise ValueError("insufficient seasonal history")
        self._history = training.copy()

    def predict(self, horizon: int) -> pd.DataFrame:
        if self._history is None or horizon < 1:
            raise ValueError("forecaster is not fitted or horizon is invalid")
        frames = []
        for name, group in self._history.groupby("unique_id", sort=True):
            frames.append(
                pd.DataFrame(
                    {
                        "unique_id": str(name),
                        "ds": pd.date_range(
                            group.ds.max(), periods=horizon + 1, freq=self.frequency
                        )[1:],
                        "prediction": np.resize(group.y.to_numpy()[-self.season :], horizon),
                    }
                )
            )
        return pd.concat(frames, ignore_index=True)


class LibraryForecaster:
    """The private engine is an untyped third-party boundary; public frames are checked."""

    def __init__(self, algorithm: AlgorithmSpec, forecast: ForecastSpec) -> None:
        """A forecaster for ``algorithm`` (an id or old spelling) under ``forecast``.

        Raises:
            ValueError: ``algorithm`` is not a catalog forecaster this class fits.
        """
        resolved = algorithm_catalog.resolve(algorithm.algorithm_id, "forecasting")[0].id
        if resolved not in _STATSFORECAST | {"mlforecast-random-forest"}:
            raise ValueError(f"{resolved} is not a library forecaster")
        self.algorithm = algorithm.fit_copy()
        #: The canonical catalog id, whatever spelling the contract carries.
        self.algorithm_id = resolved
        self.forecast = forecast
        self._engine: Any = None
        self.fit_warnings: tuple[str, ...] = ()

    def fit(self, training: pd.DataFrame) -> None:
        """Fit the library engine for this id on ``training`` (one thread, warnings kept)."""
        frame = training.copy()
        # The external task axis is aware UTC; libraries receive the same regular
        # numerical calendar as naive UTC labels. This does not reinterpret source time.
        frame["ds"] = frame.ds.dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[ns]")
        season = self.forecast.seasonal_periods[0] if self.forecast.seasonal_periods else 1
        frequency = FREQUENCIES[self.forecast.frequency]
        with warnings.catch_warnings(record=True) as observed, single_threaded():
            warnings.simplefilter("always")
            if self.algorithm_id in _STATSFORECAST:
                from statsforecast import StatsForecast
                from statsforecast.models import AutoARIMA, AutoETS

                if self.algorithm_id == "autoets":
                    params = ETSParameters.model_validate_json(
                        json.dumps(self.algorithm.parameters)
                    )
                    model: Any = AutoETS(
                        season_length=season, model=params.model, alias="prediction"
                    )
                else:
                    params_arima = ARIMAParameters.model_validate_json(
                        json.dumps(self.algorithm.parameters)
                    )
                    model = AutoARIMA(
                        season_length=season,
                        alias="prediction",
                        start_p=0,
                        start_q=0,
                        start_P=0,
                        start_Q=0,
                        max_d=1,
                        max_D=1,
                        stepwise=True,
                        approximation=True,
                        **params_arima.model_dump(exclude={"schema_version"}),
                    )
                self._engine = StatsForecast(models=[model], freq=frequency, n_jobs=1)
                self._engine.fit(frame)
            else:
                from mlforecast import MLForecast

                params_ml = MLParameters.model_validate_json(json.dumps(self.algorithm.parameters))
                if training.groupby("unique_id").size().min() <= max(params_ml.lags) + 1:
                    raise ValueError(
                        "training history must exceed the largest lag by at least two rows"
                    )
                # The pooled forest is the catalog's random-forest regressor with
                # every argument set from this forecaster's versioned parameters.
                estimator = algorithm_catalog.build_estimator(
                    "random-forest",
                    "regression",
                    {
                        "n_estimators": params_ml.n_estimators,
                        "max_depth": params_ml.max_depth,
                        "random_state": params_ml.random_state,
                        "n_jobs": 1,
                        "min_samples_leaf": 2,
                    },
                )
                self._engine = MLForecast(
                    models={"prediction": estimator},
                    freq=frequency,
                    lags=list(params_ml.lags),
                    date_features=["hour", "dayofweek"],
                    num_threads=1,
                )
                self._engine.fit(frame, static_features=[])
        self.fit_warnings = tuple(dict.fromkeys(str(item.message) for item in observed))

    def predict(self, horizon: int) -> pd.DataFrame:
        if self._engine is None or horizon < 1:
            raise ValueError("forecaster is not fitted or horizon is invalid")
        with single_threaded():
            result = pd.DataFrame(self._engine.predict(h=horizon))
        result["unique_id"] = result.unique_id.astype(str)
        result["ds"] = pd.to_datetime(result.ds, utc=True)
        return (
            result[["unique_id", "ds", "prediction"]]
            .sort_values(["unique_id", "ds"])
            .reset_index(drop=True)
        )


def make_forecaster(algorithm: AlgorithmSpec, forecast: ForecastSpec) -> Forecaster:
    """The forecaster ``algorithm`` names, with its parameters validated.

    The id may be a catalog id or an old spelling (``statsforecast.autoets``);
    both build the same forecaster.

    Raises:
        UnknownForecasterError: The id is not a catalog forecaster this adapter
            builds (Prophet is the model registry's).
        ValueError: The contract is not a forecasting one, uses external future
            covariates, records another library version than the one
            installed, or has invalid parameters.
    """
    if algorithm.task != "forecasting" or set(algorithm.capabilities) != {"forecast"}:
        raise ValueError("forecast adapter requires the forecasting task/capability")
    if forecast.future_features:
        raise ValueError(
            "external future covariates are unsupported; calendar features are derived from time"
        )
    algorithm_id = forecaster_id(algorithm.algorithm_id)
    if algorithm.implementation_version != algorithm_catalog.library_version(algorithm_id):
        raise ValueError("forecast implementation version does not match installed package")
    if algorithm_id == TRAILING_MEAN.id:
        window = TrailingParameters.model_validate_json(json.dumps(algorithm.parameters)).window
        return TrailingMean(FREQUENCIES[forecast.frequency], window)
    if algorithm_id in _SEASONAL:
        params = SeasonalParameters.model_validate_json(json.dumps(algorithm.parameters))
        season = params.season_length or (
            forecast.seasonal_periods[0] if forecast.seasonal_periods else 1
        )
        if algorithm_id == "naive":
            if params.season_length not in (None, 1):
                raise ValueError("naive baseline only supports a one-step season")
            season = 1
        return SeasonalForecaster(FREQUENCIES[forecast.frequency], season)
    if algorithm_id == "autoets":
        ETSParameters.model_validate_json(json.dumps(algorithm.parameters))
    elif algorithm_id == "autoarima":
        ARIMAParameters.model_validate_json(json.dumps(algorithm.parameters))
    else:
        MLParameters.model_validate_json(json.dumps(algorithm.parameters))
    return LibraryForecaster(algorithm, forecast)
