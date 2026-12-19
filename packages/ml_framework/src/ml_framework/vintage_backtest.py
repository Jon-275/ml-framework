"""Compare fiscal forecasts with signed closes using only history known at issue."""

from dataclasses import dataclass, field
from datetime import datetime
from fractions import Fraction

from ml_contracts import canonical_digest
from ml_contracts.base import PositiveInt
from pydantic import Field, JsonValue

from .fiscal_periods import (
    Close,
    CloseHistory,
    FiscalCalendar,
    Selection,
    Unit,
    _Name,
    _Record,
    _Time,
    forecast_targets,
    history_at,
    review_at,
)


class Origin(_Record):
    """Issue a forecast after the last training close and before the first target."""

    issued_at: _Time
    training_end: _Name = Field(repr=False)
    first_target: _Name = Field(repr=False)


class VintagePlan(_Record):
    """Use fixed counts of fiscal periods throughout a development backtest."""

    origins: tuple[Origin, ...] = Field(min_length=1)
    window: PositiveInt
    season: PositiveInt
    horizon: PositiveInt


@dataclass(frozen=True, repr=False)
class Forecast:
    """Exact predictions and seasonal scale, all in the declared minor units."""

    series: str
    target: str
    horizon: int
    lead: int
    naive: int
    seasonal: int
    drift: Fraction
    scale: Fraction

    def _identity(self) -> JsonValue:
        """Encode rational values without a floating-point conversion."""
        return [
            self.series,
            self.target,
            self.horizon,
            self.lead,
            self.naive,
            self.seasonal,
            str(self.drift),
            str(self.scale),
        ]


@dataclass(frozen=True, repr=False)
class Comparison:
    """One forecast paired with its exact signed actual and revision."""

    forecast: Forecast
    actual: int
    revision: str


@dataclass(frozen=True)
class Fold:
    """One issue, with a separate identity for each stage of the comparison."""

    issued_at: datetime
    training_revisions: tuple[str, ...] = field(repr=False)
    training_digest: str
    forecast_digest: str
    review_digest: str
    rows: tuple[Comparison, ...] = field(repr=False)


@dataclass(frozen=True)
class Backtest:
    """Private development evidence. Retain its plan, calendar and source separately."""

    unit: Unit
    source_revision: str = field(repr=False)
    source_digest: str
    cutoff: datetime
    folds: tuple[Fold, ...]

    @property
    def zero_scale_rows(self) -> int:
        """Count matched rows that cannot support a seasonal scaled error."""
        return sum(row.forecast.scale == 0 for fold in self.folds for row in fold.rows)


@dataclass(frozen=True, repr=False)
class _Window:
    """Validated training and review selections for one origin."""

    training: Selection
    targets: tuple[str, ...]
    gap: int
    review: Selection


def _windows(
    calendar: FiscalCalendar,
    history: CloseHistory,
    plan: VintagePlan,
    cutoff: datetime,
    revisions: tuple[str, ...],
) -> list[_Window]:
    """Resolve every required period and pin before the first calculation."""
    if plan.window < 2 * plan.season:
        raise ValueError("require at least two seasons of training history")
    if not isinstance(revisions, tuple) or len(revisions) != plan.horizon * len(plan.origins):
        raise ValueError("supply one revision per forecast target")
    labels = tuple(p.label for p in calendar.periods)
    windows: list[_Window] = []
    previous_end = -1
    next_target = 0
    for i, origin in enumerate(plan.origins):
        if windows and origin.issued_at <= windows[-1].training.cutoff:
            raise ValueError("issue times must increase")
        targets = forecast_targets(
            calendar, issued_at=origin.issued_at, first=origin.first_target, horizon=plan.horizon
        )
        first = labels.index(targets[0])
        if first < next_target:
            raise ValueError("use ordered, non-overlapping target windows")
        if origin.training_end not in labels:
            raise ValueError("undeclared training end")
        end = labels.index(origin.training_end)
        start = end + 1 - plan.window
        if end <= previous_end or start < 0 or end >= first:
            raise ValueError("advance complete training windows before the first target")
        training = history_at(
            calendar, history, periods=labels[start : end + 1], origin=origin.issued_at
        )
        pins = revisions[i * plan.horizon : (i + 1) * plan.horizon]
        review = review_at(calendar, history, periods=targets, revisions=pins, cutoff=cutoff)
        windows.append(_Window(training, targets, first - end - 1, review))
        previous_end = end
        next_target = first + plan.horizon
    return windows


@dataclass(frozen=True, repr=False)
class _Fit:
    """Sufficient statistics for a single series at one issue."""

    cycle: tuple[int, ...]
    slope: Fraction
    scale: Fraction


def _fit(values: tuple[int, ...], season: int) -> _Fit:
    """Estimate per-period drift and mean absolute seasonal change on history alone."""
    slope = Fraction(values[-1] - values[0], len(values) - 1)
    change = sum(abs(values[i] - values[i - season]) for i in range(season, len(values)))
    return _Fit(values[-season:], slope, Fraction(change, len(values) - season))


def _forecast(
    training: tuple[Close, ...], targets: tuple[str, ...], gap: int, season: int
) -> tuple[Forecast, ...]:
    """Advance over unpublished periods before emitting horizon one."""
    # Each selected close has the same complete roster sorted by series.
    fits = {}
    for index, amount in enumerate(training[0].amounts):
        values = tuple(c.amounts[index].value for c in training)
        fits[amount.series] = _fit(values, season)
    forecasts = []
    for horizon, target in enumerate(targets, 1):
        lead = gap + horizon
        for series, fit in fits.items():
            last = fit.cycle[-1]
            seasonal = fit.cycle[(lead - 1) % season]
            forecasts.append(
                Forecast(
                    series,
                    target,
                    horizon,
                    lead,
                    last,
                    seasonal,
                    last + lead * fit.slope,
                    fit.scale,
                )
            )
    return tuple(forecasts)


def _compare(window: _Window, season: int, index: int) -> Fold:
    """Freeze predictions before pairing them with the pinned observations."""
    training = window.training
    try:
        forecasts = _forecast(training.closes, window.targets, window.gap, season)
    except ArithmeticError:
        raise ValueError(f"forecast calculation failed at origin {index}") from None
    for f in forecasts:
        if (
            type(f.horizon) is not int
            or not 1 <= f.horizon <= len(window.targets)
            or f.target != window.targets[f.horizon - 1]
            or type(f.lead) is not int
            or f.lead != window.gap + f.horizon
            or type(f.naive) is not int
            or type(f.seasonal) is not int
            or not isinstance(f.drift, Fraction)
            or not isinstance(f.scale, Fraction)
            or f.scale < 0
        ):
            raise ValueError("invalid forecast offsets or amounts")
    identity = canonical_digest(
        {
            "method": "fiscal-naive-seasonal-drift-v1",
            "training": training.selection_digest,
            "season": season,
            "forecasts": [f._identity() for f in forecasts],
        }
    )
    actuals = {
        (c.period, a.series): (a.value, c.revision) for c in window.review.closes for a in c.amounts
    }
    rows = []
    for prediction in forecasts:
        key = (prediction.target, prediction.series)
        if key not in actuals:
            raise ValueError("unexpected or duplicate forecast key")
        actual, revision = actuals.pop(key)
        rows.append(Comparison(prediction, actual, revision))
    if actuals:
        raise ValueError(f"incomplete predictions: {len(actuals)} missing")
    return Fold(
        training.cutoff,
        tuple(c.revision for c in training.closes),
        training.selection_digest,
        identity,
        window.review.selection_digest,
        tuple(rows),
    )


def compare_vintages(
    calendar: FiscalCalendar,
    history: CloseHistory,
    plan: VintagePlan,
    *,
    cutoff: datetime,
    revisions: tuple[str, ...],
) -> Backtest:
    """Compare naive, seasonal and drift forecasts on the same complete fiscal panel.

    Supply one review revision per target in origin order, then horizon order.
    The cutoff applies to review only. Training uses each issue time. The first
    target may follow a gap. Predictions count every step from the training end.
    Raise ValueError on invalid plans, unavailable closes or incomplete results.
    """
    calendar = FiscalCalendar.model_validate(calendar)
    history = CloseHistory.model_validate(history)
    plan = VintagePlan.model_validate(plan)
    windows = _windows(calendar, history, plan, cutoff, revisions)
    folds = tuple(_compare(window, plan.season, i) for i, window in enumerate(windows, 1))
    return Backtest(
        calendar.unit,
        history.source_revision,
        windows[0].training.source_digest,
        windows[0].review.cutoff,
        folds,
    )
