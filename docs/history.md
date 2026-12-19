# Build historical features

Supply an observation key, the complete entity key and the time of the decision.
For each feature version, record when it took effect and when it first became
available to the decision maker. Use timezone-aware times at microsecond
precision or coarser. Keep IDs as strings when leading zeros matter.

Run this example in the installed Python environment. A late correction arrives
on January 5. The January 3 observation must retain the original count.

```python
from datetime import UTC, datetime
from ml_framework.history import Fact, Query, build_history

account = ("west", "0042")
start = datetime(2025, 1, 1, tzinfo=UTC)
queries = [Query(key=(day,), entity=account, cutoff=start.replace(day=day)) for day in (3, 5)]
facts = [
    Fact(
        entity=account,
        feature="sessions",
        effective_at=start,
        known_at=start.replace(day=day),
        value=count,
    )
    for day, count in [(2, 10), (5, 18)]
]
result = build_history(queries, facts, features=("sessions",), source_revision="usage-v3")
assert [row.matches[0].value for row in result.rows] == [10, 18]
print(result.digest)
```

Both times must be at or before the cutoff. The latest effective time wins.
For that time, the latest known correction wins. Duplicate versions and
duplicate observation keys stop the build. Use the same entity fields in the
same order everywhere. The integer 1 and the string "1" identify distinct entities.

Rows follow query order. Matches follow feature order. A missing match is
`None`. A matched fact with `value=None` records an explicit null. Retain the
matched times when mapping rows to training data. Use the result digest as
the preparation revision when freezing that snapshot. It covers the complete
input, including future facts, the requested features and the source revision.
Reordering queries or facts keeps the digest unchanged.

This in-memory operation assumes the supplied history is complete and its
timestamps accurate. It cannot recover overwritten source values.

## Freeze a history recipe

Use the development checkout after `uv sync --locked`. Run the previous
example first in the same Python session. This example keeps everything in
memory. It adds an explicit recipe to the same queries and facts.

```python
from ml_contracts import HistoryRecipe, load_contract
from ml_framework.history import build_recipe_history

recipe = HistoryRecipe(
    source_revision="usage-v3",
    observation_key=("integer",),
    entity_key=("string", "string"),
    features=("sessions",),
    absent="reject",
    null="keep",
)
saved = recipe.model_dump_json()
restored = load_contract("history-recipe", saved)
assert isinstance(restored, HistoryRecipe)


def reconstruct(revision, expected=None):
    return build_recipe_history(
        queries,
        facts,
        recipe=restored,
        source_revision=revision,
        expected_digest=expected,
    )


first = reconstruct("usage-v3")
assert first.history == result
try:
    reconstruct("usage-v4", first.digest)
except ValueError as error:
    print(error)
else:
    raise AssertionError("Unexpected revision accepted")
replay = reconstruct("usage-v3", first.digest)
assert replay == first
print([row.matches[0].value for row in replay.history.rows])
```

Expect `source revision differs from the history recipe`, then `[10, 18]`.
In an application, pass the revision reported by the source reader. Supply
the previously saved digest on replay. A different revision stops the build
before reading either input. An interrupted read raises an error. Reopen both
inputs before retrying.

Each key tuple declares types in field order. Keep the two text fields of
`("west", "0042")` in that order. A numeric ID of 42 fails this recipe.
The checks include future facts and unrequested features. The
`point-in-time-v1` method applies the same inclusive cutoffs and correction
order as the first example.

Set `absent` for a slot without a qualifying fact and `null` for a selected
fact with an explicit null value. Each accepts `keep` or `reject`. A null
correction retains both timestamps and supersedes the older value.
Rejection stops the build and counts the affected slots by rejected rule.
Apply any filling or learned transformations downstream.

### Check a replay

Keep the approved recipe JSON, queries, immutable source and preparation
digest together in the [private workspace](roadmap/trust.md).

| Evidence | What it covers |
| --- | --- |
| `first.recipe.digest()` | Version, selection rule, source revision, key types, feature order and missing rules |
| `first.history.digest` | The original full input digest, including later corrections |
| `first.selection_digest` | Each query and its ordered matches, including times and absent slots |
| `first.digest` | All three identities. Use this preparation revision for a recipe build. |

Reordering either input preserves the digests. Changing a future fact changes
the preparation digest even when every selected value stays the same. If a
digest differs, stop and compare the source and recipe with the data owner.
To recover, rebuild from the original recipe, queries and source. Keep a
corrected revision and its evidence separately. A matching digest cannot
prove completeness or truthful source times.

### Verify the selection

Run `devloop tasks verify --task history-recipes`. On December 19, 2026 UTC,
the [local tests](../tests/test_history_recipes.py) at `904fbaf` compared
the [history builder](../packages/ml_framework/src/ml_framework/history.py)
with a separate in-memory SQL window join. With seed 224, 156 queries and
400 shuffled facts, all 468 slots agreed on presence, value and both times.
There were 282 absent slots, 42 selected nulls and 144 other matches.
The original example kept its digest. These synthetic checks do not
establish that an independent operator has replayed a consumer snapshot.

## Check training transforms

Before fitting, confirm when each input becomes available. A holiday known
on the decision date can be a `known_future` feature. An outcome recorded
later must stay out of the feature list. A declaration cannot establish
when a value was actually known. Check the source history with its owner.

The [preprocessor](../packages/ml_framework/src/ml_framework/preprocessing.py)
and [tabular factory dispatcher](../packages/ml_framework/src/ml_framework/algorithm_catalog.py)
recheck supplied datasets, including copies made with `model_copy`. If you see
`Invalid training dataset`, check for the target in the feature list, a
selected `after_outcome` column or disagreement with the embedded schema.
Correct the mapping and rebuild from the approved recipe and source. Keep
earlier evidence private. Use a new run ID if any input changed.

From the synced development checkout, run
`devloop tasks verify --task training-transforms`. The
[synthetic tests](../tests/test_training_transforms.py) at `ee94778` on
December 19, 2026 UTC used 12 accounts over 24 UTC days. With a three-period
label horizon, two periods immediately before each test block were excluded.
The three six-day test blocks started on days 6, 12 and 18, counting from zero.

| Cross-validation design | Training rows by fold | Test rows per fold |
| --- | --- | --- |
| Earlier periods | 48, 120, 192 | 72 |
| Earlier periods with four accounts held out per fold | 32, 80, 128 | 24 |

In all six logistic regression folds, changing excluded values, missingness,
categories or labels left the learned medians, scaling statistics and category
lists unchanged. Transformed rows matched a separate calculation using only
eligible observations. Changing training amounts and adding a training
category changed the learned values.

The standard classification, regression and clustering trainers used a
separate split. Of 288 rows, 144 trained the model, 36 went to validation,
60 stayed reserved for audit and 48 fell in the two gaps. All three fitted
transforms agreed with the training rows. Scores can change when validation
data changes. These checks cover the tested built-in pipelines. A custom
factory receives a checked dataset when supplied, but its fitting logic
needs separate review.
