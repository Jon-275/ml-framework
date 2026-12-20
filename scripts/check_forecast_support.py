"""Run the fixed N02c forecast trial with no training, files or activation."""

import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import timedelta
from statistics import NormalDist, fmean

import numpy as np
from ml_contracts import (
    ForecastEvaluationRecord,
    ForecastFold,
    SeriesForecastMetric,
    assess_candidate,
    canonical_digest,
)
from ml_framework.promotion_evidence import ForecastSupportPlan, forecast_gain, review_forecast

from examples.sparse_series import END, FIRST, POLICY
from scripts.check_cluster_interval import weighted_draws

REPETITIONS = 1000
DRAWS = 1000


@dataclass(frozen=True)
class Case:
    """One registered sampling design."""

    name: str
    truth: float = 0.0
    series: int = 24


CASES = (
    Case("null"),
    Case("useful", 0.25),
    Case("adverse", -0.25),
    Case("shock"),
    Case("overlap"),
    Case("sparse", series=3),
    Case("mixed"),
    Case("floor", series=4),
)


@dataclass(frozen=True)
class Trial:
    """Retain legacy and review outcomes separately."""

    status: str
    eligible: bool
    series: int
    covered: bool
    draws: int
    error: float
    reasons: tuple[str, ...]


def wilson(k: int, n: int) -> tuple[float, float, float] | None:
    """Return the observed rate and two-sided 95% Wilson limits, unknown if empty."""
    if not 0 <= k <= n:
        raise ValueError("invalid denominator")
    if not n:
        return None
    z = NormalDist().inv_cdf(0.975)
    p = k / n
    middle = k + z * z / 2
    half = z * math.sqrt(k * (1 - p) + z * z / 4)
    return p, max(0.0, (middle - half) / (n + z * z)), min(1.0, (middle + half) / (n + z * z))


def rates(rows: list[Trial]) -> dict[str, object]:
    """Use all attempts for the unconditional rate and only supported trials otherwise."""
    counts = Counter(r.status for r in rows)
    n = len(rows)
    supported = counts["recommend"] + counts["retain"]
    valid = n - counts["invalid"]
    usable = sum(r.draws for r in rows)
    return dict(
        trials=n,
        series_counts=dict(Counter(r.series for r in rows)),
        legacy_eligible=sum(r.eligible for r in rows),
        supported=supported,
        recommended=counts["recommend"],
        retained=counts["retain"],
        withheld=counts["withheld"],
        invalid=counts["invalid"],
        reasons=dict(Counter(reason for r in rows for reason in r.reasons)),
        all_rate=wilson(counts["recommend"], n),
        supported_rate=wilson(counts["recommend"], supported),
        legacy_coverage=wilson(sum(r.covered for r in rows), valid),
        requested_draws=n * DRAWS,
        usable_draws=usable,
        excluded_draws=valid * DRAWS - usable,
        unverified_draws=counts["invalid"] * DRAWS,
        max_error=max((r.error for r in rows), default=None),
    )


def accepted(name: str, rows: list[Trial]) -> bool:
    """Fail on any unexpected refusal, arithmetic discrepancy or missed design target."""
    if len(rows) != REPETITIONS:
        return False
    unsupported = {"shock": "unsupported dependence", "overlap": "overlapping horizons"}
    allowed = (
        (3, 24) if name == "mixed" else tuple(case.series for case in CASES if case.name == name)
    )
    for r in rows:
        if r.series not in allowed or r.draws != DRAWS or not 0 <= r.error <= 1e-12:
            return False
        reason = "insufficient independent series" if r.series == 3 else unsupported.get(name)
        if reason:
            if r.status != "withheld" or r.reasons != (reason,):
                return False
        elif r.reasons or r.status != ("recommend" if r.eligible else "retain"):
            return False
    n = sum(r.status != "withheld" for r in rows)
    k = sum(r.status == "recommend" for r in rows)
    if name in ("shock", "overlap", "sparse"):
        return n == 0
    if name == "mixed":
        limits = wilson(k, n)
        return (
            limits is not None and n < len(rows) and limits[2] - limits[1] <= 0.10 and k / n <= 0.05
        )
    if n != REPETITIONS:
        return False
    return {
        "null": k / n <= 0.05,
        "useful": k / n >= 0.85,
        "adverse": k / n <= 0.01,
        "floor": abs(k / n - 1 / 16) <= 0.03,
    }[name]


def design(index: int, n: int) -> ForecastSupportPlan:
    """Freeze the window and synthetic identities before seeing any gains."""
    case = CASES[index]
    step = 12 if case.name == "overlap" else 24
    return ForecastSupportPlan(
        policy_digest=POLICY.digest(),
        candidate_sha256=canonical_digest(["forecast-trial", index, "candidate"]),
        reference_sha256=canonical_digest(["forecast-trial", index, "reference"]),
        series=tuple(f"s{i:02d}" for i in range(n)),
        windows=tuple(
            (t, t + timedelta(hours=1), t + timedelta(hours=24))
            for t in (FIRST + timedelta(hours=i * step) for i in range(3))
        ),
        horizon=24,
        min_series=4,
        dependence="common_shock" if case.name == "shock" else "independent",
    )


def record(
    plan: ForecastSupportPlan, panel: str, artifact: str, errors: np.ndarray
) -> ForecastEvaluationRecord:
    """Encode the same constant series errors in each origin's summary."""
    metrics = tuple(
        SeriesForecastMetric(series_id=s, rows=24, scale=1.0, mase=float(x))
        for s, x in zip(plan.series, errors, strict=True)
    )
    folds = tuple(
        ForecastFold(
            cutoff=t,
            evaluation_start=start,
            evaluation_end=end,
            panel_digest=canonical_digest({"panel": panel, "cutoff": t.isoformat()}),
            training_rows=len(metrics) * 672,
            series=metrics,
        )
        for t, start, end in plan.windows
    )
    return ForecastEvaluationRecord(
        model_id=POLICY.model_id,
        run_id=f"trial-{panel}",
        artifact_sha256=artifact,
        policy_digest=plan.policy_digest,
        panel_digest=panel,
        score=fmean(errors),
        expected_rows=len(metrics) * 72,
        predicted_rows=len(metrics) * 72,
        data_checks="passed",
        artifact_checks="passed",
        folds=folds,
        evaluated_at=END,
    )


def trial(index: int, repetition: int) -> Trial:
    """Exercise production gain, decision and support review on one reproducible draw."""
    case = CASES[index]
    seed = [270902, index, repetition]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
    n = (3, 24)[int(rng.integers(2))] if case.name == "mixed" else case.series
    plan = design(index, n)
    pin = plan.digest()
    if case.name == "floor":
        gains = rng.choice(np.array([-0.5, 0.5]), size=n)
    elif case.name == "shock":
        gains = np.full(n, rng.uniform(-0.5, 0.5))
    else:
        gains = case.truth + rng.uniform(-0.5, 0.5, size=n)
    panel = canonical_digest([*seed])
    a = record(plan, panel, plan.candidate_sha256, 1 - gains)
    b = record(plan, panel, plan.reference_sha256, np.ones(n))
    material = {
        "panel": panel,
        "candidate": plan.candidate_sha256,
        "reference": plan.reference_sha256,
    }
    estimate = forecast_gain(POLICY, 1 - gains, np.ones(n), a.expected_rows, {**material})
    if not estimate:
        raise ArithmeticError("missing estimate")
    decision = assess_candidate(POLICY, a, b, decided_at=END, gain=estimate)
    digest = decision.digest()
    review = review_forecast(
        plan, POLICY, a, b, decision, expected_plan=pin, expected_decision=digest
    )
    if (
        decision.digest() != digest
        or review.gain != estimate.gain
        or review.legacy_lower_bound != estimate.lower_bound
        or estimate.resamples != DRAWS
        or estimate.alpha != 0.05
        or review.events != 72 * n
        or review.series != n
    ):
        raise ValueError("changed legacy evidence")
    draw_seed = int(canonical_digest({"bootstrap": {**material}})[:16], 16)
    indices = np.random.Generator(np.random.PCG64(draw_seed)).integers(n, size=(DRAWS, n))
    draws = np.sort(weighted_draws(gains, indices))
    point = fmean(gains)
    lower = min(point, (draws[49] + 19 * draws[50]) / 20)
    error = max(abs(point - estimate.gain), abs(lower - estimate.lower_bound))
    return Trial(
        review.status,
        decision.status == "eligible",
        n,
        estimate.lower_bound <= case.truth,
        int(np.isfinite(draws).sum()),
        float(error),
        review.blockers,
    )


def emit(event: str, **fields: object) -> None:
    """Flush each case to retain failures and allow incomplete output detection."""
    print(json.dumps({"event": event, **fields}, allow_nan=False), flush=True)


def main() -> int:
    """Require every case to pass once, retaining refusal and failure counts."""
    emit(
        "start",
        python=sys.version.split()[0],
        numpy=np.__version__,
        repetitions=REPETITIONS,
        draws=DRAWS,
        seed=270902,
        policy_digest=POLICY.digest(),
    )
    passed = True
    for index, case in enumerate(CASES):
        rows = []
        for i in range(REPETITIONS):
            try:
                rows.append(trial(index, i))
            except (ValueError, ArithmeticError, TypeError) as exc:
                emit("invalid", case=case.name, replication=i, reason=type(exc).__name__)
                rows.append(Trial("invalid", False, 0, False, 0, 0.0, (type(exc).__name__,)))
        ok = accepted(case.name, rows)
        emit("case", name=case.name, truth=case.truth, **rates(rows), passed=ok)
        passed &= ok
    emit("complete", passed=passed)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
