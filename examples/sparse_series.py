"""Enumerate a zero-mean forecast experiment under the unchanged demo policy."""

import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from itertools import product
from statistics import fmean

import numpy as np
from ml_contracts import (
    ForecastEvaluationRecord,
    ForecastFold,
    PromotionDecision,
    SeriesForecastMetric,
    assess_candidate,
    canonical_digest,
)
from ml_delivery.forecast_demo import demo_forecast_policy
from ml_framework.promotion_evidence import (
    ForecastReview,
    ForecastSupportPlan,
    forecast_gain,
    review_forecast,
)

SERIES, WINDOWS, HOURS = 3, 3, 24
POLICY = demo_forecast_policy(SERIES, WINDOWS, HOURS)
FIRST = datetime(2026, 1, 1, tzinfo=UTC)
END = FIRST + timedelta(hours=WINDOWS * HOURS)


def _panel(series: int) -> str:
    """Identify the fixed synthetic roster without using scored outcomes."""
    return canonical_digest(
        {"study": "sparse-series", "series": series, "windows": WINDOWS, "hours": HOURS}
    )


def _record(errors: tuple[float, ...], run_id: str) -> ForecastEvaluationRecord:
    """Repeat each series' constant scaled error at all three nonoverlapping origins."""
    panel = _panel(len(errors))
    metrics = tuple(
        SeriesForecastMetric(series_id=f"s{i}", rows=HOURS, scale=1.0, mase=error)
        for i, error in enumerate(errors)
    )
    folds = tuple(
        ForecastFold(
            cutoff=origin,
            evaluation_start=origin + timedelta(hours=1),
            evaluation_end=origin + timedelta(hours=HOURS),
            panel_digest=canonical_digest({"panel": panel, "cutoff": origin.isoformat()}),
            training_rows=len(errors) * 672,
            series=metrics,
        )
        for origin in (FIRST + timedelta(hours=i * HOURS) for i in range(WINDOWS))
    )
    events = sum(m.rows for fold in folds for m in fold.series)
    return ForecastEvaluationRecord(
        model_id=POLICY.model_id,
        run_id=run_id,
        artifact_sha256=canonical_digest(list(errors)),
        policy_digest=POLICY.digest(),
        panel_digest=panel,
        score=fmean(errors),
        expected_rows=events,
        predicted_rows=events,
        data_checks="passed",
        artifact_checks="passed",
        folds=folds,
        evaluated_at=END,
    )


def panels() -> Iterator[
    tuple[tuple[float, ...], ForecastEvaluationRecord, ForecastEvaluationRecord, PromotionDecision]
]:
    """Give each sign vector probability 1/8 and compare against unit scaled error."""
    base = (1.0,) * SERIES
    for i, gains in enumerate(product((-0.5, 0.5), repeat=SERIES)):
        run_id = f"synthetic-sparse-series-{i}"
        reference = _record(base, run_id)
        errors = tuple(1.0 - gain for gain in gains)
        candidate = _record(errors, run_id)
        estimate = forecast_gain(
            POLICY,
            np.array(errors),
            np.array(base),
            candidate.expected_rows,
            {
                "panel": candidate.panel_digest,
                "candidate": candidate.artifact_sha256,
                "reference": reference.artifact_sha256,
            },
        )
        decision = assess_candidate(POLICY, candidate, reference, decided_at=END, gain=estimate)
        yield gains, candidate, reference, decision


def support_reviews() -> tuple[ForecastReview, ...]:
    """Freeze the four-series floor and all eight synthetic comparisons before scoring."""
    plans = []
    for errors in product((1.5, 0.5), repeat=SERIES):
        # Constant errors identify these synthetic forecasters, not a fitted model.
        plan = ForecastSupportPlan(
            policy_digest=POLICY.digest(),
            candidate_sha256=canonical_digest(list(errors)),
            reference_sha256=canonical_digest([1.0] * SERIES),
            series=tuple(f"s{i}" for i in range(SERIES)),
            windows=tuple(
                (t, t + timedelta(hours=1), t + timedelta(hours=HOURS))
                for t in (FIRST + timedelta(hours=i * HOURS) for i in range(WINDOWS))
            ),
            horizon=HOURS,
            min_series=4,
            dependence="independent",
        )
        plans.append((plan, plan.digest()))
    return tuple(
        review_forecast(
            plan,
            POLICY,
            candidate,
            reference,
            decision,
            expected_plan=digest,
            expected_decision=decision.digest(),
        )
        for (plan, digest), (_, candidate, reference, decision) in zip(plans, panels(), strict=True)
    )


if __name__ == "__main__":
    results = list(panels())
    print(
        json.dumps(
            {
                "synthetic": True,
                "eligible_panels": sum(d.status == "eligible" for _, _, _, d in results),
                "panels": [
                    {"series_gains": gains, "decision": decision.model_dump(mode="json")}
                    for gains, _, _, decision in results
                ],
            },
            allow_nan=False,
        )
    )
