"""Run the frozen M09b experiment once. See engineering/roadmap/sampling.md."""

from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, dataclass, replace

import numpy as np
from ml_framework.resampling import ClusterPlan, Member, PairedLoss, _estimate, cluster_interval

CASES = ((0.0, 1), (0.0, 8), (0.25, 1), (0.25, 8))
REPETITIONS = 2000
DRAWS = 1999
TOLERANCE = 1e-12


@dataclass(frozen=True)
class Trial:
    """Record the largest discrepancy over the point, draws and lower bound."""

    lower: float | None
    error: float
    attempted: int
    usable: int
    blockers: tuple[str, ...]


@dataclass
class Summary:
    """Keep counts for one case, including every supported refusal."""

    case: int
    completed: int = 0
    covered: int = 0
    positive: int = 0
    attempted: int = 0
    usable: int = 0
    error: float = 0
    refused: int = 0

    @property
    def passed(self) -> bool:
        """Require the entire case and the prespecified inclusive coverage limits."""
        return (
            self.completed == REPETITIONS
            and self.refused == 0
            and self.attempted == self.usable == REPETITIONS * DRAWS
            and 0 <= self.error <= TOLERANCE
            and 1860 <= self.covered <= 1940
            and 0 <= self.positive <= REPETITIONS
            and (self.case >= 2 or self.covered + self.positive == REPETITIONS)
        )


def emit(event: str, **values: object) -> None:
    """Flush each record so partial output cannot be mistaken for a complete run."""
    print(json.dumps({"event": event, **values}, allow_nan=False), flush=True)


def weighted_draws(means: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Count multiplicity in each row independently of the engine's indexed mean."""
    size = len(means)
    labels = indices + np.arange(len(indices))[:, None] * size
    counts = np.bincount(labels.ravel(), minlength=len(indices) * size).reshape(-1, size)
    return np.asarray((counts * means).sum(axis=1) / size, dtype=float)


def audit(reductions: np.ndarray, seed: tuple[int, ...], *, common_shock: bool = False) -> Trial:
    """Compare engine calculations with separate arithmetic from the raw reductions."""
    clusters, length = reductions.shape
    roster = tuple(Member(f"p{i:04d}", f"c{i // length:03d}") for i in range(reductions.size))
    plan = ClusterPlan(
        roster, "cluster", "common_shock" if common_shock else "independent", "loss", seed
    )
    pairs = tuple(
        PairedLoss(member, max(float(delta), 0.0), max(-float(delta), 0.0))
        for member, delta in zip(roster, reductions.flat, strict=True)
    )
    means = np.array([sum(map(float, group)) / length for group in reductions])
    reference: list[np.ndarray] = []
    error = 0.0

    def compare(indices: np.ndarray, actual: np.ndarray) -> None:
        """Accumulate reference draws and the maximum absolute error without re-sampling."""
        nonlocal error
        expected = weighted_draws(means, indices)
        reference.append(expected)
        if not np.isfinite(expected).all():
            raise ArithmeticError("invalid reference draws")
        error = max(error, float(np.max(np.abs(actual - expected))))

    result = _estimate(plan, pairs, compare)
    if result.blockers:
        return Trial(None, error, result.attempted, result.usable, result.blockers)
    if (
        result.lower_95 is None
        or result.gain is None
        or result.matched != reductions.size
        or result.clusters != clusters
    ):
        raise ValueError("missing estimate or count mismatch")
    point = sum(map(float, means)) / clusters
    ordered = np.sort(np.concatenate(reference))
    if len(ordered) != DRAWS or not all(map(math.isfinite, (result.lower_95, result.gain, point))):
        raise ArithmeticError("invalid reference comparison")
    error = max(error, abs(result.gain - point), abs(result.lower_95 - float(ordered[99])))
    return Trial(result.lower_95, error, result.attempted, result.usable, ())


def replication(case: int, index: int) -> Trial:
    """Draw the cluster effects before the residuals, using a separate bootstrap stream."""
    truth, length = CASES[case]
    seed = (270901, case, index)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence((*seed, 0))))
    effects = rng.standard_normal((100, 1))
    reductions = truth + effects + 0.5 * rng.standard_normal((100, length))
    return audit(reductions, (*seed, 1))


def controls() -> list[dict[str, object]]:
    """Each control must fail for the intended reason before any sampling."""
    roster = tuple(Member(str(i), str(i)) for i in range(30))
    plan = ClusterPlan(roster, "cluster", "independent", "loss", (270901,))
    rows = tuple(PairedLoss(m, 1, 0) for m in roster)
    cases = [
        ("one", replace(plan, roster=roster[:1]), rows[:1], "insufficient clusters"),
        ("29", replace(plan, roster=roster[:-1]), rows[:-1], "insufficient clusters"),
        ("repeat", plan, rows + rows[:1], "duplicate pair"),
        ("undeclared", replace(plan, cluster_key=None), rows, "missing cluster key"),
        ("shock", replace(plan, dependence="common_shock"), rows, "unsupported dependence"),
    ]
    results = []
    for name, design, data, reason in cases:
        result = cluster_interval(design, data)
        passed = (
            result.blockers == (reason,)
            and result.lower_95 is None
            and result.gain is None
            and result.attempted == 0
        )
        results.append(
            dict(name=name, passed=passed, reasons=result.blockers, attempted=result.attempted)
        )
    return results


def complete(cases: list[Summary]) -> bool:
    """Refuse pooled, reordered, duplicate or incomplete case summaries."""
    return [s.case for s in cases] == list(range(len(CASES))) and all(s.passed for s in cases)


def main() -> int:
    """Emit one machine-readable record per stage. Only a final pass succeeds."""
    case = index = -1
    try:
        emit(
            "start",
            python=sys.version.split()[0],
            numpy=np.__version__,
            cases=CASES,
            repetitions=REPETITIONS,
            draws=DRAWS,
            tolerance=TOLERANCE,
            seed="PCG64 SeedSequence([270901, case, replication, stream]), data 0, bootstrap 1",
        )
        negative = controls()
        emit("controls", results=negative)
        summaries = []
        for case, (truth, length) in enumerate(CASES):
            summary = Summary(case)
            for index in range(REPETITIONS):
                trial = replication(case, index)
                summary.completed += 1
                if not math.isfinite(trial.error):
                    raise ArithmeticError("nonfinite discrepancy")
                summary.attempted += trial.attempted
                summary.usable += trial.usable
                summary.error = max(trial.error, summary.error)
                if trial.lower is None:
                    summary.refused += 1
                    emit("refusal", case=case, index=index, **asdict(trial))
                else:
                    summary.covered += int(trial.lower <= truth)
                    summary.positive += int(trial.lower > 0)
            summaries.append(summary)
            emit(
                "case",
                **asdict(summary),
                truth=truth,
                length=length,
                excluded=summary.attempted - summary.usable,
                coverage=summary.covered / REPETITIONS,
                above_zero=summary.positive / REPETITIONS,
                passed=summary.passed,
            )
        passed = complete(summaries) and len(negative) == 5 and all(c["passed"] for c in negative)
        emit("complete", passed=passed)
        return 0 if passed else 1
    except Exception as error:
        category = "io" if isinstance(error, OSError) else "computation"
        try:
            emit("incomplete", case=case, index=index, category=category)
        except OSError:
            return 1
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
