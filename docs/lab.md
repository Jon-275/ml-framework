# Practice with synthetic data

Use the [source setup](install.md#run-the-examples-from-source). Run each
section from the repository root. Some steps deliberately use invalid
inputs so you can see what the framework protects. The examples keep all data local.

## Check a probability comparison

A retailer predicts renewal twice for each of six accounts. How many
independent accounts contributed to the apparent improvement?

A digest identifies the exact inputs and result. This example tries a
deliberately incorrect digest, then checks the saved one with the rows
in reverse order.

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
The 12 rows represent six accounts. The empty parentheses mean that the
comparison has no blockers. Sorting the rows differently leaves the
result unchanged. [Work through the calculation](compare.md#measure-probability-error).

## Profile a ten-row file

Keep the same shell open through all three steps. Create a temporary
workspace, generate a small file and check it against its field mapping.

```sh
w=$(mktemp -d)
tool=.venv/bin/ml-delivery
"$tool" --workspace "$w" init --example renewal-review --rows 10
d="$w/decisions/renewal-review"
"$tool" --workspace "$w" inspect-data --mapping "$d/fields.json" --input "$d/example.csv"
```

Verify ten valid rows and an empty issue list. Only then freeze the file
as an immutable snapshot. Try grouping the training summary by usage.

```sh
"$tool" --workspace "$w" freeze-data --mapping "$d/fields.json" --input "$d/example.csv" --snapshot train
"$tool" --workspace "$w" profile-data --snapshot train --task classification --group-by usage
```

The second command returns exit code 2 and `INVALID_INPUT`. Usage is
numeric. A group needs a suitable text or Boolean field. Omit the grouping
to inspect the same snapshot.

```sh
"$tool" --workspace "$w" profile-data --snapshot train --task classification
```

Expect six training rows, two validation rows, two audit rows and no
purged rows. Sparse groups can cause the tool to withhold statistics.
A withheld value is unknown. Avoid replacing it with zero. A profile
describes the data and gives no permission to deploy.

## Replay a correction

An account had 10 recorded sessions on January 3. A correction to 18
became available on January 5. A January 3 prediction must still see 10.
The event time says when a fact applied. The knowledge time says when a
decision maker could have used it. Both times must be at or before the cutoff.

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

The mismatched source produces `source revision differs from the history recipe`.
The matching source prints `True` and `[10, 18]`. With real inputs, reopen
the identified extract and its original queries. Keep the actual source
revision even when the new values look more accurate.

## Score eight new accounts

Use an unused path. This [batch example](../examples/score_batch.py)
fits a local reference and candidate, activates the qualifying model in
the synthetic workspace and removes the outcome from eight incoming rows.

```sh
.venv/bin/python -BI examples/score_batch.py --new-workspace work/incoming-example
```

Expect `"refused": true` and `"rows": 8`. The first request deliberately
reverses feature order. The corrected request uses the declared order
and the same batch ID because the invalid request stopped before reservation.

Copy the exact `snapshot` value from the output into a shell variable
with `snapshot='paste-the-value-here'`. Repeat the valid request.

```sh
.venv/bin/ml-delivery --workspace work/incoming-example score-active --model-id synthetic-renewal --snapshot "$snapshot" --run-id incoming
```

Check that `prediction_digest` equals the first output’s `digest`.
An identical retry returns the recorded batch. Use a new ID for changed
inputs. Stop if the digest changes or the saved model identity is missing.

[Prepare a file](data.md) · [Understand model selection](models.md) · [User guide](README.md)
