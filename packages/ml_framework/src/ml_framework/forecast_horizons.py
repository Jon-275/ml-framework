"""Check fiscal forecast errors and coverage of predeclared symmetric bands."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction

from ml_contracts import canonical_digest

from .fiscal_periods import CloseHistory, FiscalCalendar, Unit
from .vintage_backtest import Backtest, Comparison, VintagePlan, compare_vintages


@dataclass(frozen=True, repr=False)
class Score:
    """Additive amounts in minor units for one method on supported rows only."""

    count: int
    actual: int
    predicted: Fraction
    absolute: Fraction
    hits: int

    @property
    def signed(self) -> Fraction:
        """Total error, positive for overprediction."""
        return self.predicted - self.actual

    @property
    def bias(self) -> Fraction:
        """Mean signed error per supported series and target."""
        return self.signed / self.count

    @property
    def mae(self) -> Fraction:
        """Mean absolute error before cancellation between rows."""
        return self.absolute / self.count

    @property
    def coverage(self) -> Fraction:
        """Fraction of supported actuals inside or on the prescribed endpoints."""
        return Fraction(self.hits, self.count)


@dataclass(frozen=True, repr=False)
class Metrics:
    """Separate estimates for three methods on the same observations."""

    naive: Score
    seasonal: Score
    drift: Score


@dataclass(frozen=True, repr=False)
class Summary:
    """Count unsupported rows separately from the overlapping zero-scale diagnostic."""

    matched: int
    unsupported: int
    zero_scale: int
    metrics: Metrics | None

    @property
    def reason(self) -> str | None:
        """Explain any excluded rows, including a completely masked result."""
        return "no band declared" if self.unsupported else None


@dataclass(frozen=True, repr=False)
class PeriodResult:
    """One signed target period, with its original issue time and forecast lead."""

    issued_at: datetime
    target: str
    revision: str
    horizon: int
    lead: int
    summary: Summary


@dataclass(frozen=True, repr=False)
class IssueIdentity:
    """Keep the forecast and band independent of the signed review."""

    issued_at: datetime
    training_digest: str
    forecast_digest: str
    band_digest: str
    review_digest: str


@dataclass(frozen=True, repr=False)
class HorizonReport:
    """Private descriptive results. Horizons are ordered from one to the plan limit."""

    unit: Unit
    source_revision: str
    source_digest: str
    cutoff: datetime
    half_widths: tuple[int | None, ...]
    identities: tuple[IssueIdentity, ...]
    periods: tuple[PeriodResult, ...]
    horizons: tuple[Summary, ...]
    total: Summary


def _score(actuals: tuple[int, ...], forecasts: Iterable[int | Fraction], width: int) -> Score:
    """Measure errors per series before adding their magnitudes."""
    predicted = absolute = Fraction(0)
    hits = 0
    for actual, prediction in zip(actuals, forecasts, strict=True):
        error = abs(Fraction(prediction) - actual)
        predicted += prediction
        absolute += error
        hits += int(error <= width)
    return Score(len(actuals), sum(actuals), predicted, absolute, hits)


def _period(rows: list[Comparison], width: int | None) -> Summary:
    """Withhold the entire period when its horizon was explicitly unsupported."""
    zero_scale = sum(r.forecast.scale == 0 for r in rows)
    if width is None:
        return Summary(len(rows), len(rows), zero_scale, None)
    actuals = tuple(r.actual for r in rows)
    metrics = Metrics(
        _score(actuals, (r.forecast.naive for r in rows), width),
        _score(actuals, (r.forecast.seasonal for r in rows), width),
        _score(actuals, (r.forecast.drift for r in rows), width),
    )
    return Summary(len(rows), 0, zero_scale, metrics)


def _pool(scores: list[Score]) -> Score:
    """Pool counts and amounts before dividing, never average period rates."""
    return Score(
        sum(s.count for s in scores),
        sum(s.actual for s in scores),
        sum((s.predicted for s in scores), Fraction(0)),
        sum((s.absolute for s in scores), Fraction(0)),
        sum(s.hits for s in scores),
    )


def _total(groups: list[Summary]) -> Summary:
    """Reconcile all matched rows while scoring only supported periods."""
    included = [s.metrics for s in groups if s.metrics is not None]
    metrics = None
    if included:
        metrics = Metrics(
            _pool([m.naive for m in included]),
            _pool([m.seasonal for m in included]),
            _pool([m.drift for m in included]),
        )
    return Summary(
        sum(s.matched for s in groups),
        sum(s.unsupported for s in groups),
        sum(s.zero_scale for s in groups),
        metrics,
    )


def report_horizons(
    calendar: FiscalCalendar,
    history: CloseHistory,
    plan: VintagePlan,
    *,
    cutoff: datetime,
    revisions: tuple[str, ...],
    half_widths: tuple[int | None, ...],
) -> HorizonReport:
    """Evaluate the original development roster using a fixed band per horizon.

    Give one half-width in integer minor units per horizon, shared by all methods.
    Zero requires an exact match. None excludes the horizon from every estimate
    here. Use compare_vintages separately to review all raw point predictions.
    Raise ValueError for malformed rules or an incomplete backtest.
    """
    plan = VintagePlan.model_validate(plan)
    if (
        not isinstance(half_widths, tuple)
        or len(half_widths) != plan.horizon
        or any(w is not None and (type(w) is not int or w < 0) for w in half_widths)
    ):
        raise ValueError("supply one nonnegative integer half-width or None per horizon")
    result = compare_vintages(calendar, history, plan, cutoff=cutoff, revisions=revisions)
    try:
        return _summarize(result, half_widths)
    except ArithmeticError:
        raise ValueError("forecast report calculation failed") from None


def _summarize(result: Backtest, half_widths: tuple[int | None, ...]) -> HorizonReport:
    """Group the freshly validated pairs by period and horizon."""
    periods = []
    identities = []
    by_horizon: list[list[Summary]] = [[] for _ in half_widths]
    for fold in result.folds:
        band_digest = canonical_digest(
            {
                "rule": "fiscal-symmetric-inclusive-v1",
                "forecast": fold.forecast_digest,
                "half_widths": list(half_widths),
            }
        )
        identities.append(
            IssueIdentity(
                fold.issued_at,
                fold.training_digest,
                fold.forecast_digest,
                band_digest,
                fold.review_digest,
            )
        )
        # The backtest guarantees exactly one complete target per issue and horizon.
        groups: list[list[Comparison]] = [[] for _ in half_widths]
        for row in fold.rows:
            groups[row.forecast.horizon - 1].append(row)
        for i, rows in enumerate(groups):
            first = rows[0]
            forecast = first.forecast
            summary = _period(rows, half_widths[i])
            by_horizon[i].append(summary)
            periods.append(
                PeriodResult(
                    fold.issued_at,
                    forecast.target,
                    first.revision,
                    forecast.horizon,
                    forecast.lead,
                    summary,
                )
            )
    horizons = tuple(_total(groups_at_step) for groups_at_step in by_horizon)
    return HorizonReport(
        result.unit,
        result.source_revision,
        result.source_digest,
        result.cutoff,
        half_widths,
        tuple(identities),
        tuple(periods),
        horizons,
        _total([p.summary for p in periods]),
    )
