"""Reconcile a synthetic consumer ledger before comparing terminal balances."""

import csv
import io
import sys
from fractions import Fraction
from pathlib import Path

from ml_contracts import SimulationInputs, canonical_digest, load_contract
from ml_framework.simulation import (
    Comparison,
    ComparisonPlan,
    Endpoint,
    PathOutcome,
    Submission,
    compare_policies,
)

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
SCENARIO_PIN = "b8155b17117b15e82d5e8d9598a975e52077b9a9d4759c97d8250b9bc9c3b599"
PLAN_PIN = "eba479d6dd8fc9177dff9126b9e9ccb6bf256fe4437061cdda6f2c2ed0c4f716"
PLAN = ComparisonPlan(
    scenario_digest=SCENARIO_PIN,
    reference_policy="fixed-v1",
    candidate_policy="indexed-v1",
    endpoint=Endpoint(
        name="closing-balance", periods=3, period_unit="year", unit="usd", ticks_per_unit=100
    ),
    lower_tail_ticks=10027,
)
BASE_BP = 250
OPENING_CENTS = 10020
WITHDRAWAL_CENTS = 250
HEADER = (
    "scenario_digest,revision,currency,policy,path_id,year,"
    "opening_cents,rate_bp,interest_cents,withdrawal_cents,closing_cents"
).split(",")
type Ledger = dict[tuple[str, str, str], list[str]]


def _read_ledger(raw: bytes, scenario: SimulationInputs) -> Ledger:
    """Check the complete policy, path and year roster before using any balances."""
    try:
        reader = csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True)
        if next(reader, None) != HEADER:
            raise ValueError("check ledger columns")
        rows: Ledger = {}
        binding = [SCENARIO_PIN, scenario.assumptions_revision, PLAN.endpoint.unit]
        for row in reader:
            if len(row) != len(HEADER) or row[:3] != binding:
                raise ValueError("check ledger width, scenario, revision and currency")
            key = row[3], row[4], row[5]
            if key in rows:
                raise ValueError("duplicate ledger entry")
            rows[key] = row[6:]
    except (csv.Error, UnicodeError):
        raise ValueError("invalid cash-flow CSV") from None
    expected = {
        (policy, path.path_id, str(year))
        for policy in (PLAN.reference_policy, PLAN.candidate_policy)
        for path in scenario.paths
        for year in scenario.grid
    }
    if rows.keys() != expected:
        raise ValueError("ledger must contain each policy, path and year exactly once")
    return rows


def _submission(scenario: SimulationInputs, ledger: Ledger, policy: str) -> Submission:
    """Require exact integer fields and carry each verified close into the next year."""
    outcomes = []
    for path in scenario.paths:
        cash = OPENING_CENTS
        for point in path.inputs:
            rate = BASE_BP if policy == PLAN.reference_policy else BASE_BP + point.value
            # Round once to cents, ties to even, before the annual withdrawal.
            credit = round(Fraction(cash * rate, 10000))
            close = cash + credit - WITHDRAWAL_CENTS
            expected = [str(v) for v in (cash, rate, credit, WITHDRAWAL_CENTS, close)]
            if ledger[policy, path.path_id, str(point.period)] != expected:
                raise ValueError("check the opening, rate, interest, withdrawal and close")
            cash = close
        outcomes.append(PathOutcome(path_id=path.path_id, ticks=cash))
    return Submission(
        policy=policy,
        source="simulated",
        inputs=scenario,
        scenario_digest=SCENARIO_PIN,
        endpoint=PLAN.endpoint,
        outcomes=tuple(outcomes),
    )


def reconcile(scenario_bytes: bytes, ledger_bytes: bytes) -> Comparison:
    """Verify the original scenario and all annual entries or withhold the comparison."""
    scenario = load_contract("simulation", scenario_bytes)
    if (
        not isinstance(scenario, SimulationInputs)
        or scenario.assumptions_revision != "r1"
        or scenario.assumptions_digest != canonical_digest({"base_rate_bp": BASE_BP})
        or scenario.digest() != SCENARIO_PIN
    ):
        raise ValueError("restore the frozen scenario and assumptions")
    ledger = _read_ledger(ledger_bytes, scenario)
    return compare_policies(
        PLAN,
        _submission(scenario, ledger, PLAN.reference_policy),
        _submission(scenario, ledger, PLAN.candidate_policy),
        expected_digest=PLAN_PIN,
    )


def main() -> int:
    """Print descriptive results for the two bundled synthetic paths only."""
    try:
        comparison = reconcile(
            (FIXTURES / "simulation.json").read_bytes(),
            (FIXTURES / "simulated-cashflow.csv").read_bytes(),
        )
    except (OSError, ValueError):
        print("Comparison withheld. Check both fixture files and their revisions.", file=sys.stderr)
        return 1
    report = comparison.report
    print(
        f"Synthetic paths {report.paths}, path-years {report.path_periods}, "
        f"excluded {report.excluded}"
    )
    print(
        f"Indexed minus fixed in cents {[row.ticks for row in comparison.deltas]}, "
        f"mean {report.mean_delta_ticks}"
    )
    print(
        f"At or below {report.plan.lower_tail_ticks} cents, "
        f"fixed {report.reference_tail}/{report.paths}, "
        f"indexed {report.candidate_tail}/{report.paths}"
    )
    print("Sampling error unestimated. Predictive accuracy was not assessed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
