"""Compare supplied partitions and forecast grids without reconstructing estimators."""

from collections import Counter, defaultdict
from datetime import datetime
from statistics import fmean

from ml_contracts.analysis import Measure, MetricRecord, Support, Uncertainty, direction_for
from ml_contracts.base import ContractBase, Digest, Identifier, NonEmpty, PositiveInt
from ml_contracts.workflow import Evaluation


class AssignmentPair(ContractBase):
    """Two matched cluster names and, if provided, common frozen coordinates."""

    key: Identifier
    entity: Identifier
    cutoff: datetime
    candidate: NonEmpty
    reference: NonEmpty
    coordinates: tuple[float, ...]


class ForecastPair(ContractBase):
    """Both methods predict the same target from the same origin and training scale."""

    key: Identifier
    entity: Identifier
    cutoff: datetime
    lead: PositiveInt
    candidate: float
    reference: float
    actual: float
    scale: float | None


class MatchedPanel(ContractBase):
    """Bind the ordered private panel to both frozen input identities."""

    config: Digest
    snapshot_digest: Digest
    population: tuple[AssignmentPair, ...] | tuple[ForecastPair, ...]


def _metric(
    name: Measure,
    values: tuple[float, float | None] | None,
    *,
    scope: str,
    support: Support,
    source: str,
    floor: float | None,
    unit: str,
    zero_scale: bool = False,
) -> MetricRecord:
    """Withhold unavailable metrics and distinguish descriptive differences from bounds."""
    candidate, reference = values if values is not None else (None, None)
    direction = direction_for(name)
    gain = None
    if candidate is not None and reference is not None:
        gain = (candidate - reference) * (1 if direction == "maximize" else -1)
    return MetricRecord(
        id=name,
        scope=scope,
        source=source,
        status="available" if values else "undefined",
        reason="Descriptive only"
        if values
        else "Zero scale"
        if zero_scale
        else "Insufficient support",
        unit=unit,
        direction=direction,
        candidate=candidate,
        baseline=reference,
        gain=gain,
        minimum_gain=floor,
        support=support,
        uncertainty=Uncertainty(
            method="Descriptive only",
            level=None,
            lower=None,
            upper=None,
            seed=None,
            resample="None",
            attempted=None,
            usable=None,
            omitted=None,
        ),
    )


def partitions(
    rows: tuple[AssignmentPair, ...], rule: Evaluation, digest: str, *, min_cell: int = 1
) -> tuple[MetricRecord, ...]:
    """Measure label agreement independently of the shared coordinates needed for silhouette."""
    from sklearn.metrics import adjusted_rand_score, silhouette_score

    first = [r.candidate for r in rows]
    second = [r.reference for r in rows]
    support = Support(
        rows=len(rows), units=len(rows), events=None, series=None, groups=1 if rows else 0
    )
    values = None
    enough = bool(rows) and all(
        min(Counter(vals).values()) >= max(rule.min_group_units, min_cell)
        for vals in (first, second)
    )
    if (
        enough
        and rows[0].coordinates
        and all(len(r.coordinates) == len(rows[0].coordinates) for r in rows)
        and all(1 < len(set(labels)) < len(rows) for labels in (first, second))
    ):
        x = [r.coordinates for r in rows]
        values = (float(silhouette_score(x, first)), float(silhouette_score(x, second)))
    return (
        _metric(
            "silhouette",
            values,
            scope="Common frozen Euclidean coordinates",
            support=support,
            source=digest,
            floor=rule.minimum_improvement,
            unit="score",
        ),
        _metric(
            "adjusted_rand",
            (float(adjusted_rand_score(first, second)), None) if enough else None,
            scope="Agreement between supplied partitions after matching keys",
            support=support,
            source=digest,
            floor=None,
            unit="score",
        ),
    )


def grid(rows: tuple[ForecastPair, ...], rule: Evaluation, digest: str) -> tuple[MetricRecord, ...]:
    """Give each series one vote and never substitute validation error for training scale."""
    series: dict[str, list[ForecastPair]] = defaultdict(list)
    for row in rows:
        series[row.entity].append(row)
    support = Support(
        rows=len(rows), units=len(series), events=None, series=len(series), groups=1 if rows else 0
    )

    def loss(field: str, scaled: bool) -> float:
        """Average errors within a series before averaging over series."""
        return fmean(
            fmean(
                abs(getattr(r, field) - r.actual) / (r.scale if scaled and r.scale else 1)
                for r in group
            )
            for group in series.values()
        )

    values = None
    if rows and all(r.scale is not None and r.scale > 0 for r in rows):
        values = (loss("candidate", True), loss("reference", True))
    scope = "Matched hourly targets, equal weight per series"
    return (
        _metric(
            "mase",
            values,
            scope=scope,
            support=support,
            source=digest,
            floor=rule.minimum_improvement,
            unit="ratio",
            zero_scale=any(r.scale == 0 for r in rows),
        ),
        _metric(
            "mae",
            (loss("candidate", False), loss("reference", False)) if rows else None,
            scope=scope,
            support=support,
            source=digest,
            floor=None,
            unit="kW",
        ),
    )
