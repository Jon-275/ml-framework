# Verify shared simulation inputs

Before comparing policies, fix the simulated inputs independently. Save the
approved generator version, assumptions, complete paths and scenario digest
in the consumer’s private records. Check both submissions against the same
digest. Comparing only the two files would miss a shared omission.

## Validate one scenario

Use the development ML Contracts package. From the repository root after
`uv sync --locked`, run the following read-only checks on the
[synthetic fixture](../../tests/fixtures/simulation.json).

```sh
uv run --locked ml-contracts validate simulation tests/fixtures/simulation.json
uv run --locked ml-contracts schema simulation
```

Validation prints `valid`, `kind` and the digest for one scenario. The schema
describes the fields. Python also checks path IDs and complete chronological
coverage. The [contract](../../packages/ml_contracts/src/ml_contracts/simulation.py)
accepts one integer value per period per path. All paths start at period 1.
Use a single period unit and consecutive periods. Values are signed 64-bit
ticks. Divide by `ticks_per_unit` to recover the measurement in `unit`.
Record a nonnegative 64-bit seed and the actual inputs. A seed alone does
not identify the realized paths.

## Compare the declared inputs

The example reverses the path order to represent a second submission.
In a study, pass each policy’s original file bytes to `load_contract` before
any transformation. Both `json.loads` and `model_validate_json` can silently
discard conflicting duplicate keys. Keep the original pin even if both
submissions have changed.

```python
import json
from pathlib import Path

from ml_contracts import SimulationInputs, load_contract, match_simulation_inputs

pin = "b8155b17117b15e82d5e8d9598a975e52077b9a9d4759c97d8250b9bc9c3b599"
raw = Path("tests/fixtures/simulation.json").read_bytes()
reference = load_contract("simulation", raw)
second = reference.model_dump(mode="json")
second["paths"].reverse()
candidate = load_contract("simulation", json.dumps(second))
assert isinstance(reference, SimulationInputs)
assert isinstance(candidate, SimulationInputs)
common = match_simulation_inputs(
    reference,
    candidate,
    reference_policy="fixed",
    candidate_policy="indexed",
    expected_digest=pin,
)
print(len(common.paths), sum(len(path.inputs) for path in common.paths))
```

Expect `2 6`. There are two sampling units and six path-periods. Reordering
paths preserves the digest. Reordering periods fails validation. If a check
fails, preserve the rejected submission privately. Check the generator,
assumptions revision and digest, units, path IDs, grid and values. Restore
the frozen scenario or register a new one. Never fill gaps or compare only
the common subset.

The consumer verifies the source, assumptions, execution records and
independence of paths. The input check cannot detect deliberate relabeling
of observed values. It runs neither policy and estimates no predictive
accuracy. Keep simulations separate from observed outcomes.

## M11a local review

On December 19, 2026 UTC, the local engineering review used the hand-written
fixture above at `1b0b542`. The toy generator declaration uses version 1 and
seed 17. No generator ran. Revision r1 binds the project’s
`canonical_digest({"base_rate_bp": 250})`. The two paths contain
`[10, 0, -5]` and `[-1, 3, 4]` rate ticks at 10,000 ticks per unit, one value
per year. The digest and counts matched the example.

```sh
uv run --locked python scripts/export_schemas.py --check
devloop tasks verify --task simulation-inputs
```

Schema checks and 109 focused tests passed. The
[contract tests](../../packages/ml_contracts/tests/test_simulation.py)
confirmed that removing a period, changing a value on both sides, repeating
a policy ID or submitting an observed label blocks pairing. Invalid and
missing files returned exit code 1 without exposing the test marker.
No exceptions were accepted. This closes the local input check only.
Policy results and cash-flow reconciliation remain separate tasks.

## Compare two policies on shared paths

Use the [engine comparison](../../packages/ml_framework/src/ml_framework/simulation.py)
to check one terminal measure per path. Before opening outcomes, freeze the
scenario, the two policy versions and their roles, the measure and its horizon,
the scale and a lower-tail cutoff. Retain the plan digest separately.

Run the example from the repository root with the development ML Framework and
ML Contracts wheels or after `uv sync --locked`. It reads the fixture and compares
invented terminal balances in cents. The input shocks use a different scale.
The engine runs no policies and writes no files.

```python
from pathlib import Path

from ml_contracts import SimulationInputs, load_contract
from ml_framework.simulation import (
    ComparisonPlan,
    Endpoint,
    PathOutcome,
    Submission,
    compare_policies,
)

scenario = "b8155b17117b15e82d5e8d9598a975e52077b9a9d4759c97d8250b9bc9c3b599"
pin = "99a4111cfab56761d038ea992f7e29c9b9964bc3b6ca4affc098a1b0f845f618"
endpoint = Endpoint(name="balance", periods=3, period_unit="year", unit="usd", ticks_per_unit=100)
plan = ComparisonPlan(
    scenario_digest=scenario,
    reference_policy="fixed",
    candidate_policy="indexed",
    endpoint=endpoint,
    lower_tail_ticks=10,
)
assert plan.digest() == pin


def submit(policy: str, a: int, b: int) -> Submission:
    """Use the same synthetic fixture for each policy in this example."""
    inputs = load_contract("simulation", Path("tests/fixtures/simulation.json").read_bytes())
    assert isinstance(inputs, SimulationInputs)
    return Submission(
        policy=policy,
        source="simulated",
        inputs=inputs,
        scenario_digest=scenario,
        endpoint=endpoint,
        outcomes=(PathOutcome(path_id="a", ticks=a), PathOutcome(path_id="b", ticks=b)),
    )


result = compare_policies(
    plan, submit("fixed", 12, 5), submit("indexed", 10, 10), expected_digest=pin
)
report = result.report
print([row.ticks for row in result.deltas], report.mean_delta_ticks)
print(report.reference_tail, report.candidate_tail, report.paths)
```

Expect `[-2, 5] 3/2` and `1 2 2`. Subtract fixed from indexed on each path.
The average difference is 1.5 cents per path. At or below ten cents, fixed
counts one path and indexed counts both. Equality counts. All six path-years
contribute just two terminal observations. These descriptive counts establish
neither a preferred policy nor predictive accuracy.

In a study, use each submission’s original inputs and independently recorded
outcome metadata. The engine checks their declarations against the plan.
It cannot confirm how the policies ran or how the balances were calculated.
Keep individual differences and small aggregates private. The report binds
each set of path IDs and ticks to a digest. Preserve the original submissions
to reproduce it. For a mismatch, check each policy, path roster, scale and
scenario revision against the original plan. Never drop an unmatched path.
The [comparison tests](../../tests/test_simulation_comparison.py) cover
missing paths, swapped roles, retries and large integers.

## Reconcile a synthetic cash-flow ledger

Check how each policy arrived at its final balance. This
[consumer example](../../examples/simulated_cashflow.py) reads the
[scenario](../../tests/fixtures/simulation.json) and a separate
[ledger](../../tests/fixtures/simulated-cashflow.csv). It requires the
development engine and contracts. Run it from the repository root.
It makes no payments or file changes.

```sh
uv run --locked python examples/simulated_cashflow.py
```

Each path starts with 10,020 US cents. Fixed v1 uses 250 basis points each
year. Indexed v1 adds the path’s annual shock to 250. Multiply the opening
balance by the rate in basis points and divide by 10,000. Round interest to
the nearest cent, with ties to even, then withdraw 250 cents. Carry the
closing balance forward. These rules belong to the example consumer.

| Policy | Path | Year 1 close | Year 2 close | Year 3 close |
| --- | --- | ---: | ---: | ---: |
| Fixed v1 | a | 10,020 | 10,020 | 10,020 |
| Fixed v1 | b | 10,020 | 10,020 | 10,020 |
| Indexed v1 | a | 10,031 | 10,032 | 10,028 |
| Indexed v1 | b | 10,019 | 10,022 | 10,027 |

For fixed v1, 250.5 cents rounds to 250. For indexed v1 on path a, the
first rate is 260 basis points. Interest of 260.52 cents rounds to 261,
so the first close is 10,020 + 261 − 250 = 10,031 cents.

The two terminal differences, indexed minus fixed, are 8 and 7 cents.
The mean is 15/2 cents per path. At or below 10,027 cents, fixed counts
two paths and indexed counts one. The engine counts each path once.
The 12 ledger rows represent two policies on six path-years.

If the comparison is withheld, verify the original scenario, assumptions
revision, currency, policy versions and complete ledger. Reconcile every
entry even when the final balances agree. Preserve the failed inputs
separately. Changing both policies to a different revision requires a new
review.

### M11c local review

On December 19, 2026 UTC, the local engineering review used revision
`7b5c7b2` with the pinned M11a scenario and assumptions r1. The command
above reproduced the table’s terminal differences and counts.
`devloop tasks verify --task simulated-cashflow` passed. The 99 focused
checks included an [independent decimal calculation](../../tests/test_simulated_cashflow.py)
of every ledger entry. A change to r2 on both sides and offsetting one-cent
errors in two earlier years each stopped the comparison. A currency mismatch
withheld all figures and left the input unchanged. Restoring the original
ledger reproduced the same result. No exceptions were accepted.

A finite random sample of paths can differ from the simulator’s expected
result. These two hand-written paths provide no estimate of that sampling
error. Predictive accuracy requires forecasts matched to observed outcomes.
No such observations were used. Financial adoption requires authorized close history
and independent finance review. See the [M26c decision](pilots.md#application-dependencies).
