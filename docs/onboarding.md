# Choose your first workflow

| What you have | Start here | What to check |
| --- | --- | --- |
| Two sets of predictions | [Compare predictions](#compare-two-sets-of-predictions) | Paired losses, independent units and blockers |
| Accounts without outcomes | [Score eight new accounts](#score-eight-new-accounts) | Feature order and recovered batch identity |
| A new table | [Profile training rows](#profile-the-training-rows) | Mapping errors and hidden future data |
| A time series | [Run the synthetic forecast](forecasting-demo.md#synthetic-quick-start) | Origins, seasonal baseline and independent series |
| A revised observation | [Replay a correction](#replay-a-correction) | Which version was available on the decision date |
| An interrupted evaluation | [Recover the report](comparison.md#recover-a-missing-audit-report) | Original plan digest and a complete seal |

Use the [1.x interface guide](roadmap/interfaces.md) for supported calls.
Version 1.1.0 adds recovery by plan ID. Keep the
[1.0.0 packages and verification record](roadmap/stable.md) together when
reading that release. Use a disposable copy for an [upgrade rehearsal](roadmap/upgrade.md).

## Set up the synthetic examples

Use a reviewed development checkout with Python 3.12 and uv. On macOS,
install the OpenMP runtime with `brew install libomp`. Use a private local
directory without credentials. From the repository root, run
`uv sync --locked`. Stop if setup fails. Run the blocks for your chosen
task in the same shell. The prediction comparison and correction replay
work in memory. Profiling, forecasting and recovery write local workspaces.
Start each in a fresh directory and keep its files private.

## Compare two sets of predictions

Use the engine for a development comparison. When migrating from
`ml_delivery.assessment`, import `compare` from `ml_framework.assessment`.
Keep sealed evaluations and reserved outcomes in the delivery workflow.

```sh
.venv/bin/python -BI - <<'PY'
from ml_framework.assessment import compare, example, inspect_report

plan, rows = example()
try:
    inspect_report(plan, rows, "0" * 64)
except ValueError as error:
    print(error)
else:
    raise RuntimeError("Unexpected digest accepted")

retained = "eca989ae037fd44be17a0d73303b9ceb09d41d6003d2e1fe3ddbd644ec35e482"
result = inspect_report(plan, rows[::-1], retained)
print(result.rows, result.units, result.gain, result.blockers)
print(compare(plan, rows) == result)
PY
```

Expect `assessment digest mismatch`, then `12 6 0.2275 ()` and `True`.
The example pairs 12 predictions across six equally weighted entities.
Mean Brier loss falls from 0.25 to 0.0225 with no blockers. The second
read uses the [retained example digest](comparison.md) and reversed rows.
For a real mismatch, restore the original plan, predictions, versions and
recorded digest. Never derive the expected digest from the suspect report.

## Profile the training rows

Create a private workspace for ten synthetic renewals. Run each command
only after the preceding one succeeds.

```sh
w=$(mktemp -d)
tool=.venv/bin/ml-delivery
"$tool" --workspace "$w" init --example renewal-review --rows 10
d="$w/decisions/renewal-review"
"$tool" --workspace "$w" inspect-data --mapping "$d/fields.json" --input "$d/example.csv"
```

Check for ten valid rows and no issues. Inspection can report problems
even when the command exits successfully. Stop and correct those first.

```sh
"$tool" --workspace "$w" freeze-data --mapping "$d/fields.json" --input "$d/example.csv" --snapshot train
"$tool" --workspace "$w" profile-data --snapshot train --task classification --group-by usage
```

The second command exits with code 2 and reports `INVALID_INPUT` for
`group_by`. Usage is numeric. A breakdown needs a suitable string or
boolean field. Omit grouping to inspect the same snapshot.

```sh
"$tool" --workspace "$w" profile-data --snapshot train --task classification
```

Expect six training rows, two validation rows, two audit rows and zero
purged rows. `issue_counts` shows two warnings, zero blockers and two
withheld summaries. `coverage.withheld` counts one withheld table
separately. `authorized` is false. When migrating a report from whole-file
summaries, use these training counts and the recorded split digest.
Show missing statistics as unavailable. Do not replace them with zero.
Keep the workspace private. See [coverage and suppression](profile.md).

## Replay a correction

When moving from `build_history` to `build_recipe_history`, keep the
old history digest. Record the new preparation digest separately. It
also covers the selection rules and the matched facts.

```sh
.venv/bin/python -BI - <<'PY'
from datetime import UTC, datetime
from ml_contracts import HistoryRecipe
from ml_framework.history import Fact, Query, build_history, build_recipe_history

key = ("west", "0042")
start = datetime(2025, 1, 1, tzinfo=UTC)
queries = [Query(key=(d,), entity=key, cutoff=start.replace(day=d)) for d in (3, 5)]
facts = [
    Fact(entity=key, feature="sessions", effective_at=start,
         known_at=start.replace(day=d), value=v)
    for d, v in [(2, 10), (5, 18)]
]
recipe = HistoryRecipe(
    source_revision="usage-v3", observation_key=("integer",),
    entity_key=("string", "string"), features=("sessions",),
    absent="reject", null="keep",
)
retained = "36d7e58cff952973df1fcddeea8661e3dc0251083ae191d822b8ce75c33a075c"

def replay(version):
    return build_recipe_history(
        queries, facts, recipe=recipe, source_revision=version, expected_digest=retained
    )

try:
    replay("usage-v4")
except ValueError as error:
    print(error)
else:
    raise RuntimeError("Unexpected revision accepted")

original = build_history(queries, facts, features=recipe.features, source_revision="usage-v3")
restored = replay("usage-v3")
print(restored.history == original)
print([row.matches[0].value for row in restored.history.rows])
PY
```

Expect `source revision differs from the history recipe`, then `True`
and `[10, 18]`. The January 5 correction was unknown on January 3.
The example retains the original inputs in memory. In an application,
reopen the matching source and queries. Pass the revision the reader
reports. Never relabel a different extract to make it pass.
See [historical evidence and replay](history.md#check-a-replay).

## Score eight new accounts

Use the development checkout with projected scoring support. For version 1.1.0,
keep the complete declared schema. The [worked example](../examples/score_batch.py)
uses a synthetic classifier. Start with a path that does not exist.

```sh
.venv/bin/python -BI examples/score_batch.py --new-workspace work/incoming-example
```

The example fits a baseline and candidate and checks activation. It deliberately
reverses the feature order and expects rejection before a batch is reserved.
It then removes only the target using `scoring_spec(model.dataset)`, freezes
the corrected input under a new snapshot ID and retries the same batch. Expect
`refused` to be true and `rows` to be 8. Use the printed snapshot ID below.

```sh
.venv/bin/ml-delivery --workspace work/incoming-example score-active --model-id synthetic-renewal --snapshot "$snapshot" --run-id incoming
```

Check that `prediction_digest` matches the printed digest. In Python call
`ml_delivery.serving.score_with_detail` with the workspace path, model,
snapshot and batch IDs. Its result matches `score_active`. New detail records
include the issuance time, input cutoff, key digest and, for a forecast, actual
fit cutoff and exclusions. Historical detail can be absent. A pinned ID stays
with its authorized release. Use a fresh ID for a different valid request.
Stop on a changed digest or lost pin and restore a verified workspace copy.
A predicted probability is not evidence of improvement. Use the [paired
comparison](#compare-two-sets-of-predictions) with mature outcomes for that.

## Check fresh installations

Read the [local integrity patch record](roadmap/releases/1.1.1.md) for candidate checks and migration risks.

For 1.1.0, follow the [installation and guide checks](roadmap/enhancements/stable.md)
for all five paths. See [the verification record](roadmap/enhancements/evidence.md)
for tested revisions and [the interface guide](roadmap/interfaces.md#find-the-test-for-a-changed-call)
for the tests behind each call.

For just the two engine examples and the profiling commands, reuse the `inspection.json` printed by
`.venv/bin/python scripts/verify_install.py` for the same revision.
Use its absolute parent directory as `build` below. Each test runs
with the installed interpreter. Use the reviewed test file from this checkout.

```sh
(
set -eu
for mode in direct rebuilt; do
    "$build/$mode-engine/bin/python" -BI tests/test_onboarding.py EngineExamples
    "$build/$mode-tabular/bin/python" -BI tests/test_onboarding.py ProfileExample
done
)
```

Require four successful test runs. Each engine run checks two cases.
Each tabular run checks one. A failed command or missing result leaves
the rehearsal incomplete.

### Historical 0.2.0.dev0 results

On December 19, 2026 UTC, the [local walkthrough checks](../tests/test_onboarding.py)
at `f33cbfb` passed twice, once per build type. They used clean installs
from `64c1cdc`, with no changes to the five package trees, lock or
installer between revisions. All three expected refusals and remedies
matched, and profiling left both snapshot files unchanged. This automated
check leaves the timed analyst trial and independent backfill review open.
