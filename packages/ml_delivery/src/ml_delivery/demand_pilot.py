"""Offline day-ahead demand comparison. No GTM dependencies or operational writes."""

import argparse
import json
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from typing import Annotated, Literal, Self

from ml_adapters import SnapshotStore
from ml_contracts import AlgorithmSpec, Contract, ForecastSpec, canonical_digest
from ml_contracts.base import Digest, NonEmpty, PositiveInt, SafeValueError
from ml_framework.data import table_digest
from ml_framework.forecasting import BacktestPlan, rolling_backtest
from pydantic import AwareDatetime, Field, model_validator

from .electricity import UCI_SHA256, prepare_electricity
from .forecast_demo import forecast_algorithm, synthetic_panel


class DemandRow(Contract):
    """One paired comparison for the hour ending at target_time."""

    forecast_origin: AwareDatetime
    target_time: AwareDatetime
    entity: NonEmpty
    actual: float
    candidate: float
    reference: float
    scale: Annotated[float, Field(gt=0)]


class MeterError(Contract):
    """Mean absolute errors in kW and dimensionless scaled errors."""

    entity: NonEmpty
    candidate_mae_kw: float
    reference_mae_kw: float
    candidate_mase: float
    reference_mase: float


def _summary(rows: tuple[DemandRow, ...]) -> tuple[MeterError, ...]:
    groups: dict[str, list[DemandRow]] = defaultdict(list)
    for row in rows:
        groups[row.entity].append(row)
    return tuple(
        MeterError(
            entity=meter,
            candidate_mae_kw=fmean(abs(r.candidate - r.actual) for r in group),
            reference_mae_kw=fmean(abs(r.reference - r.actual) for r in group),
            candidate_mase=fmean(abs(r.candidate - r.actual) / r.scale for r in group),
            reference_mase=fmean(abs(r.reference - r.actual) / r.scale for r in group),
        )
        for meter, group in sorted(groups.items())
    )


def _blockers(count: int, minimum: int, excluded: tuple[str, ...]) -> tuple[str, ...]:
    reasons = []
    if count < minimum:
        reasons.append("insufficient_series")
    if excluded:
        reasons.append("zero_scale")
    return tuple(reasons)


class DemandPilot(Contract):
    """Historical comparison only. Never conveys approval for operational use."""

    source: Literal["synthetic", "uci-321"]
    source_digest: Digest
    panel_digest: Digest
    model_digest: Digest
    reference_digest: Digest
    policy_digest: Digest
    unit: Literal["kW"] = "kW"
    rows: tuple[DemandRow, ...]
    meters: tuple[MeterError, ...]
    windows: Annotated[int, Field(ge=2, le=28)]
    minimum_series: Annotated[int, Field(ge=2)]
    audit_rows_reserved: PositiveInt
    excluded: tuple[str, ...]
    blockers: tuple[str, ...]
    attribution: NonEmpty

    @model_validator(mode="after")
    def complete_panel(self) -> Self:
        """Verify denominators, paired coverage and reported metrics on reload."""
        entities = {r.entity for r in self.rows}
        origins = sorted({r.forecast_origin for r in self.rows})
        if (
            not entities
            or len(origins) != self.windows
            or any(
                right - left != timedelta(days=1)
                for left, right in zip(origins, origins[1:], strict=False)
            )
            or entities.intersection(self.excluded)
            or len(set(self.excluded)) != len(self.excluded)
            or self.audit_rows_reserved != 24 * (len(entities) + len(self.excluded))
        ):
            raise SafeValueError("Inconsistent meter population or forecast origins")
        expected = {
            (entity, origin, origin + timedelta(hours=step))
            for entity in entities
            for origin in origins
            for step in range(1, 25)
        }
        actual = {(r.entity, r.forecast_origin, r.target_time) for r in self.rows}
        if actual != expected or len(actual) != len(self.rows):
            raise SafeValueError("Missing, repeated or unpaired hourly forecasts")
        if self.meters != _summary(self.rows) or self.blockers != _blockers(
            len(entities), self.minimum_series, self.excluded
        ):
            raise SafeValueError("Summary differs from the paired observations")
        _, _, candidate, reference, policy = _configuration(self.windows, self.minimum_series)
        if (
            self.model_digest != candidate.digest()
            or self.reference_digest != reference.digest()
            or self.policy_digest != policy
        ):
            raise SafeValueError("Demand policy or model differs from the declared replay settings")
        return self


def _season(hours: int) -> AlgorithmSpec:
    algorithm = forecast_algorithm("seasonal-naive")
    return AlgorithmSpec.model_validate(
        {**algorithm.model_dump(), "parameters": {"season_length": hours}}
    )


def _configuration(
    windows: int, minimum_series: int
) -> tuple[ForecastSpec, BacktestPlan, AlgorithmSpec, AlgorithmSpec, str]:
    """Bind the declared coverage threshold, grid and comparators to one policy."""
    forecast = ForecastSpec(
        series_column="series_id",
        time_column="model_time",
        target="load_kw",
        frequency="hourly",
        horizon=24,
        seasonal_periods=(24, 168),
        backtest_windows=windows,
    )
    plan = BacktestPlan(audit_steps=24, training_window=672, step_size=24)
    candidate = _season(168)
    reference = _season(24)
    policy = canonical_digest(
        {
            "forecast": forecast.digest(),
            "plan": plan.digest(),
            "minimum_series": minimum_series,
            "metric": "daily-mase-and-mae-kw",
            "candidate": candidate.digest(),
            "reference": reference.digest(),
        }
    )
    return forecast, plan, candidate, reference, policy


def run_pilot(
    *,
    series: int = 5,
    windows: int = 3,
    minimum_series: int = 3,
    archive: Path | None = None,
    workspace: Path | None = None,
) -> DemandPilot:
    """Compare last week's same hour to yesterday's, with a final day held back.

    A local UCI archive requires a fresh destination for its verified snapshot.
    Synthetic measurements require no files. Neither path accesses the network.
    """
    if any(type(v) is not int for v in (series, windows, minimum_series)):
        raise ValueError("Series and window counts must be integers")
    if not 1 <= series <= 20 or not 2 <= windows <= 28 or minimum_series < 2:
        raise ValueError("Use 1..20 meters, 2..28 origins and at least two required series")
    forecast, plan, candidate, reference, policy = _configuration(windows, minimum_series)
    source: Literal["synthetic", "uci-321"]
    if archive is None:
        source = "synthetic"
        spec, frame = synthetic_panel(series=series, periods=1008, seed=7)
        source_digest = table_digest(frame, spec)
        attribution = "Synthetic hourly mean demand in kW, seed 7. Demonstration only."
    else:
        if workspace is None:
            raise ValueError("Supply a fresh workspace for the public archive")
        workspace.mkdir(parents=True, exist_ok=False)
        source = "uci-321"
        prepared = prepare_electricity(workspace, archive, series=series)
        manifest, frame = SnapshotStore(workspace / "snapshots").load(str(prepared["snapshot_id"]))
        spec = manifest.spec
        if manifest.logical_digest != prepared["logical_digest"]:
            raise ValueError("Snapshot differs from prepared electricity input")
        source_digest = canonical_digest(
            {
                "archive": UCI_SHA256,
                "snapshot": manifest.logical_digest,
                "recipe": manifest.reference.preparation_revision,
            }
        )
        recipe = prepared["recipe"]
        if not isinstance(recipe, dict) or recipe["archive_sha256"] != UCI_SHA256:
            raise ValueError("Unverified archive attribution")
        attribution = " ".join(
            str(recipe[k])
            for k in (
                "citation",
                "license",
                "license_url",
                "aggregation",
                "time_basis",
                "clock_changes",
            )
        )
    result = rolling_backtest(frame, spec, forecast, candidate, reference, plan)
    rows = tuple(
        DemandRow.model_validate(
            {
                "forecast_origin": r.cutoff,
                "target_time": r.ds,
                "entity": r.unique_id,
                "actual": r.actual,
                "candidate": r.prediction,
                "reference": r.baseline,
                "scale": r.scale,
            }
        )
        for r in result.rows.itertuples(index=False)
    )
    meters = _summary(rows)
    excluded = result.excluded_zero_scale_series
    return DemandPilot(
        source=source,
        source_digest=source_digest,
        panel_digest=result.panel_digest,
        model_digest=candidate.digest(),
        reference_digest=reference.digest(),
        policy_digest=policy,
        rows=rows,
        meters=meters,
        windows=windows,
        minimum_series=minimum_series,
        audit_rows_reserved=result.audit_rows_reserved,
        excluded=excluded,
        blockers=_blockers(len(meters), minimum_series, excluded),
        attribution=attribution,
    )


def verify_pilot(pilot: DemandPilot, *, archive: Path | None = None) -> None:
    """Rebuild the whole historical result before accepting it as delivery evidence.

    Use the original local archive for UCI data. Recompute every row and each
    digest independently of the claimed values, including excluded meters.
    An exact replay confirms reproducibility only, never deployment permission.
    """
    checked = DemandPilot.model_validate(pilot)
    if (checked.source == "uci-321") != (archive is not None):
        raise ValueError("Supply the original archive only for a UCI demand pilot")
    series = len(checked.meters) + len(checked.excluded)
    with TemporaryDirectory(prefix="demand-replay-") as temporary:
        replay = run_pilot(
            series=series,
            windows=checked.windows,
            minimum_series=checked.minimum_series,
            archive=archive,
            workspace=Path(temporary) / "review" if archive is not None else None,
        )
    if checked.digest() != replay.digest():
        raise ValueError("Demand evidence differs from the independent source replay")


def main() -> None:
    """Print summary metrics without disclosing individual hourly load records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=int, default=5)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--workspace", type=Path)
    args = parser.parse_args()
    result = run_pilot(series=args.series, archive=args.archive, workspace=args.workspace)
    summary = result.model_dump(mode="json", exclude={"rows"})
    summary.update(
        comparisons=len(result.rows),
        candidate="same hour last week",
        reference="same hour yesterday",
        result_digest=result.digest(),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
