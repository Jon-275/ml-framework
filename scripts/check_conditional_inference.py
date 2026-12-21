"""Run the X03b synthetic screen registered in engineering/roadmap/inference.md."""

import math
import sys
from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np

from scripts.check_cluster_interval import DRAWS, TOLERANCE, Trial, audit, emit
from scripts.check_forecast_support import wilson

TRUTH = {"null": 0.0, "benefit": 0.65, "harm": -0.65, "shock": 0.0}
PANELS = 128
SEED = 270903
MINIMUM = 0.10


@dataclass(frozen=True)
class Result:
    """One panel and, for shared shocks, a deliberately misspecified diagnostic."""

    index: int
    actual: Trial
    naive: Trial | None = None


def trial(name: str, index: int) -> Result:
    """Use independent generator and bootstrap streams, preserving each pair of rows."""
    seed = (SEED, tuple(TRUTH).index(name), index)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence((*seed, 0))))
    shock = name == "shock"
    if shock:
        effect = 0.75 if rng.integers(2) else -0.75
        values = effect + 0.01 * rng.standard_normal((40, 2))
    else:
        effects = rng.standard_normal((40, 1))
        values = TRUTH[name] + effects + 0.25 * rng.standard_normal((40, 2))
    actual = audit(values, (*seed, 1), common_shock=shock)
    naive = audit(values, (*seed, 1)) if shock else None
    return Result(index, actual, naive)


def verified(row: Trial) -> bool:
    """Require a matched point, bound and every registered bootstrap draw."""
    return (
        row.lower is not None
        and math.isfinite(row.lower)
        and not row.blockers
        and row.attempted == row.usable == DRAWS
        and 0 <= row.error <= TOLERANCE
    )


def report(name: str, rows: list[Result]) -> dict[str, object]:
    """Keep preflight refusals separate from bad draws and from the diagnostic."""
    truth = TRUTH[name]
    complete = [r.index for r in rows] == list(range(PANELS))
    bounds = [r.actual.lower for r in rows if verified(r.actual) and r.actual.lower is not None]
    naive = [r.naive for r in rows if r.naive is not None]
    reasons = Counter(reason for r in rows for reason in r.actual.blockers)
    n = len(bounds)
    k = sum(value >= MINIMUM for value in bounds)
    covered = sum(value <= truth for value in bounds)
    false_signals = sum(r.lower is not None and r.lower >= MINIMUM for r in naive)
    if name == "shock":
        refusal = Trial(None, 0.0, 0, 0, ("unsupported dependence",))
        passed = (
            all(r.actual == refusal for r in rows)
            and len(naive) == PANELS
            and all(map(verified, naive))
            and false_signals > 0
        )
    else:
        target = {"null": k <= 0.05 * PANELS, "benefit": k >= 0.90 * PANELS, "harm": k == 0}
        passed = n == PANELS and not naive and covered >= 0.88 * PANELS and target[name]
    attempted = sum(r.actual.attempted for r in rows)
    usable = sum(r.actual.usable for r in rows)
    return {
        "passed": complete and passed,
        "panels": len(rows),
        "supported": n,
        "withheld": len(rows) - n,
        "reasons": dict(reasons),
        "recommended": k,
        "all_rate": wilson(k, len(rows)),
        "supported_rate": wilson(k, n),
        "covered": covered,
        "coverage": wilson(covered, n),
        "requested": DRAWS * len(rows),
        "not_attempted": DRAWS * len(rows) - attempted,
        "attempted": attempted,
        "usable": usable,
        "excluded": attempted - usable,
        "naive_usable": sum(r.usable for r in naive),
        "naive_recommended": false_signals,
        "naive_rate": wilson(false_signals, len(naive)),
    }


def main() -> int:
    """Emit every trial before the case summary. Only a complete passing run succeeds."""
    emit(
        "start",
        cases=TRUTH,
        panels=PANELS,
        seed=SEED,
        draws=DRAWS,
        minimum=MINIMUM,
        python=sys.version.split()[0],
        numpy=np.__version__,
    )
    passed = True
    for name in TRUTH:
        rows = []
        for i in range(PANELS):
            result = trial(name, i)
            emit("panel", case=name, **asdict(result))
            rows.append(result)
        summary = report(name, rows)
        emit("case", case=name, **summary)
        if not summary["passed"]:
            passed = False
    emit("complete", passed=passed)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
