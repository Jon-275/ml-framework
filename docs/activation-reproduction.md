# Can a draft become active?

At [9e22694](https://github.com/Jon-275/ml-framework/commit/9e226945b0ba77cd42dccafcd37dec6be5422473), the answer is **yes in a local workspace**. This is the first acceptance test in the [refactor plan](refactor-plan.md). No deployment or customer data was involved.

## Reproduce

Use the repository root, Python 3.12 and a new disposable workspace. The commands below create local synthetic records and deliberately attempt activation in that workspace. Do not substitute a shared workspace.

```sh
set -eu
uv sync --locked
mkdir -p work
ws=$(mktemp -d "$PWD/work/activation-check.XXXXXX")
model=models/synthetic-renewal/logistic-regression.json
policy=models/synthetic-renewal/policy.json

.venv/bin/ml-contracts validate model "$model"
.venv/bin/ml-delivery --workspace "$ws" prepare-demo > "$ws/preparation.json"
.venv/bin/ml-delivery --workspace "$ws" run \
  --model "$model" --policy "$policy" \
  --snapshot synthetic-v1-1500-7-db --run-id candidate > "$ws/training.json"
.venv/bin/ml-delivery --workspace "$ws" activate \
  --model "$model" --policy "$policy" --run-id candidate > "$ws/activation.json"
.venv/bin/ml-delivery --workspace "$ws" active-model --model-id synthetic-renewal
```

The final two commands characterize the current behavior. After the fix, the activation command should refuse the request. Inspect the active pointer separately if the shell stops on the refusal.

## Observed evidence

| Check | Observed |
| --- | --- |
| Contract syntax | Valid |
| Contract lifecycle | Draft |
| Frozen baseline reference | Missing |
| Validator | Reports both activation gaps and sets `activation_verified` to false |
| Comparison | Eligible, with reason `better_candidate` |
| Activation receipt | `activated` is true |
| Independent registry read | Active generation 1 |

The problem is that structural eligibility and the activation path enforce different conditions. A comparison can use a calculated baseline while the intended application still lacks a frozen reference approved for use.

## Regression tests to write first

| Input | Expected result |
| --- | --- |
| Draft, paused or missing policy or required reference | Training can remain available where allowed. Every activation path refuses and lists the blockers. |
| A named baseline whose bytes differ from the approved digest | Block before changing the registry. Merely supplying a nonempty string is insufficient. |
| Complete model with insufficient evidence | Retain the incumbent and explain sample or quality limits. |
| Complete eligible model with authority for the selected environment | Activate the exact evaluated artifact once. A repeated operation returns the same receipt. |
| A stale scheduled worker or a concurrent activation | Refuse an outdated generation or lease. Keep the newer pointer. |
| A draft already active before upgrade | Preserve the audit history. Flag the state and block new governed use until review. Provide a verified rollback or stop path. |

Exercise the CLI, Python service and scheduler. Check stored state after every refusal. A nonzero exit code alone cannot show that nothing changed. Keep an explicit, isolated demo path for a complete synthetic contract.
