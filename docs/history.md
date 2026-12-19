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

### Compare the three training paths

The [shared steps](../packages/ml_framework/src/ml_framework/training_steps.py)
build an unfitted catalog pipeline, select the declared features in order
and fit on training rows. Scoring takes keys and features from the same
normalized input. A custom factory still owns its transformations.

From a locked development checkout, run
`devloop tasks verify --task shared-training`. The acceptance tests use
synthetic data and temporary workspaces. The [comparison](../tests/test_shared_training.py)
uses [results frozen at 8e6e912](../tests/fixtures/shared_training.json)
before the refactor. Keep that reference unchanged if a check fails.

Each trainer sees the same 60 ordered keys, supplied in shuffled order.
Keys 0–35 train the pipeline, 36–47 validate supervised models and 48–59
stay reserved. Amounts include missing values. A new category appears
after training. Scoring all 60 rows checks alignment. It does not extend
the validation sample.

| Trainer | Measure | Candidate | Baseline |
| --- | --- | ---: | ---: |
| Logistic regression | Validation average precision | 0.833333 | 0.416667 from the training prior |
| Ridge regression | Validation mean absolute error in target units | 7.387882 | 7.083333 from the training median |
| K-means | Training cluster sizes by ID 0, 1 and 2 | 13, 13, 10 | No comparison |

On December 19, 2026 UTC, the local engineering review at `365febc`
passed all 171 focused checks. All 180 keyed outputs matched. Keys,
labels, assignments and split digests matched exactly. Finite predictions,
validation scores and cluster diagnostics agreed within absolute error
1e−12 with zero relative tolerance. The table rounds scores to six decimal
places. Ridge had higher error than its baseline. This exercise checks
compatibility and makes no model recommendation.

If results differ, preserve the evidence privately and check the lock,
feature order and split. Framework source contributes to run identity.
Use a fresh run ID after upgrading. Restore the original trusted
environment and workspace together for historical replay.

## Verify inference after a restart

Use the [readback drill](../examples/check_inference.py) in a synced checkout
or point a clean tabular installation at the same script. Each run creates
its own private temporary files and removes them when it finishes. Keep
joblib files in their original trusted workspace. Loading a model can
execute code. A digest alone cannot establish trust.

```sh
.venv/bin/python -BI examples/check_inference.py
devloop tasks verify --task inference-readback
```

Expect four matches each for logistic regression, ridge and k-means.
The parent retains the digest of the exact version 1 metadata, including
the candidate role, model contract, source, split, runtime and artifact.
A separate interpreter checks that digest and the current runtime before
the artifact store verifies and loads the bytes. On failure, stop and
check the installation and original training record. Never replace the
expected digest with one calculated from a suspect file.

M14b used 60 synthetic rows per model and four new keys without outcomes.
The reader reverses rows and columns, checks both missing feature cases
and verifies that two unseen strings have all-zero category indicators.
This behavior applies to this plain string feature. An explicit category
policy can reject or remap unfamiliar values. Compare keys and labels
exactly and allow an absolute difference of 1e−12 for finite scores.

On December 19, 2026 UTC, the automated drill at `c981024` matched all
12 results in each of two clean tabular installations. One used direct
wheels and the other used wheels rebuilt from source archives at `8c12feb`.
The package sources were unchanged. The [fault tests](../tests/test_inference_readback.py)
refused altered metadata, a different valid artifact reference, runtime
drift and damaged bytes before deserialization. Restoring the original
files reproduced the same results without fitting again. This checks
same-version readback only. No release was activated.

## Check time and identity boundaries

When calling [validation.splits](../packages/ml_framework/src/ml_framework/validation.py)
directly, pass timezone-aware datetimes for event times. On November 2, 2025,
01:30 occurred twice in Los Angeles. The first occurrence was 08:30 UTC and
the second was 09:30 UTC. They count as two periods. Two representations of
the same instant count as one. Strings are ordered as labels. The splitter
does not interpret offsets in text.

Pass one group ID per row. Preserve mixed integer and text IDs in a Python
list or a NumPy object array. The groups `1`, `"1"` and `"01"` are distinct.
The splitter orders integers numerically before text. A history recipe still
requires the declared type at each key position.

Use one scalar per row. Check the original source if the input is incomplete,
a group ID is a collection or timestamps cannot share a unit without losing
precision. These cases stop the split before any rows are assigned.
An array already converted to text cannot recover the
original ID types. For `ambiguous feature version`, ask the source owner to
resolve the duplicate. Reopen both inputs and check the saved digest before
using the previous revision. Preserve prior evidence. Save corrected results
separately because fold membership can change.

### Reproduce the boundary checks

From the synced development checkout, run
`devloop tasks verify --task time-boundaries`. The
[boundary tests](../tests/test_time_boundaries.py) at `739cbd8` used 16
consecutive half-hour instants with two observations each, shuffled with
seed 107. Four label horizons and six splits per horizon gave 24 comparisons
per transition. The reference assigned positions before converting to local
time.

On December 19, 2026 UTC, the direct splitter at `a7df314` disagreed with
the reference in 94 of 96 comparisons across four backward clock changes.
The corrected splitter matched all 96, plus 48 forward-clock and 144 UTC
comparisons. These deliberately selected cases measure the behavior of the
direct API. The separate snapshot example retained the same membership and
digest in both versions. The history tests also checked reordered batches,
missing facts, null corrections, duplicate versions and recovery after an
interrupted read.

### Keep future labels out of group selection

When you call `splits` with `time`, `groups` and `test_size`, the splitter
checks the length of `y` but ignores label values. Group selection still
uses the seed and group sizes across the full panel. Without a time axis,
labels can still guide stratification.

The [holdout checks](../tests/test_time_boundaries.py) at `40375af` used
eight accounts over 12 periods, seed 42 and a three-period label horizon.
With the last three periods reserved, shuffling their labels at `c7cb2f8`
changed the held accounts from 3 and 4 to 3 and 5. The corrected split
kept accounts 3 and 4 in both cases. It used 42 training rows and six test
rows. Of the other 48 rows, 18 were earlier observations of held accounts,
18 were later observations of training accounts and 12 fell in the gap.
The [refitting check](../tests/test_training_transforms.py) on the separate
12-account panel confirmed that shuffling only the 18 test labels left
the 144 training rows and learned transforms unchanged. Run both checks
with `devloop tasks verify --task time-boundaries`.

If you supplied labels to this direct grouped time holdout, keep the old
results. Rerun under a new ID, compare row membership and check class
counts before scoring. Refit the baseline and candidate on the same new
split. Report missing classes and affected metrics. Do not tune the seed
or shorten the horizon to recover a score.

## Reproduce a backfill independently

The [automated check](roadmap/README.md#automated-acceptance-for-030) covers M08c.
For an optional second opinion, run the [synthetic exercise](../examples/replay_history.py)
in a clean checkout at the revision under review. It uses temporary local
storage. It needs no credentials or production records. Keep a separate
copy of your observations before consulting the answer key.

Run `uv sync --locked` at the repository root. Record `git rev-parse HEAD`.
The following command displays three views and hides the list of changes.

```sh
.venv/bin/python -BI examples/replay_history.py | .venv/bin/python -c '
import json, sys
views = json.load(sys.stdin)
for name in ("original", "revised", "replay"):
    view = views[name]
    print(name, view["preparation"], view["logical"], view["split"])
    for row in view["rows"]:
        print(*row)
'
```

The example freezes `usage-1`, freezes `usage-2` separately and then
rebuilds `usage-1` under its original ID. Each header gives the preparation,
logical table and split digests in that order. The example checks the
original manifest digest within the run. A fresh workspace has new
extraction times, so compare the three printed digests across runs.

Read each row as account, cutoff, sessions, effective day, known day and
partition. All days are in January 2025 at midnight UTC. `absent` means
no version matched. Its two days print as `None`. `null` means a version
matched without a value. Zero is an observed count.

1. Compare the original and replay. Record the digests, row counts and
   membership of every partition. Stop if any item differs.
2. Compare the revised view with the original by account and cutoff.
   Record every change in value or either time, including timing changes
   that leave counts unchanged. Reconcile the unchanged rows too.
3. Record the reviewer, date, revision, commands, inputs, expected and
   actual results, exceptions and disposition. Keep the controlled review
   record separate from the example.

If the program stops, preserve the retained inputs and check both versions,
recipes and digests. Restore the reviewed checkout and repeat the whole
exercise. Never replace an expected digest with the result of a failed run.

<details>
<summary>Check your results after recording the comparison</summary>

Both views contain eight rows. The two accounts each contribute training
days 3 and 5, validation day 7 and test day 9. No row was purged. Five
rows changed and three stayed the same. Each triple below gives sessions,
effective day and known day.

| Account | Cutoff | Original | Revised |
| --- | ---: | --- | --- |
| 0042 | 5 | 10, 1, 2 | 12, 1, 5 |
| 0042 | 7 | 18, 6, 6 | 18, 6, 7 |
| 0042 | 9 | 18, 6, 6 | 18, 6, 7 |
| 0043 | 3 | absent | null, 1, 3 |
| 0043 | 9 | 7, 8, 8 | 0, 4, 4 |

The correction on day 5 was unavailable on day 3. The revised source
withdrew the day 8 version for 0043, so day 9 used the day 4 value.
The match count rose from seven to eight because the explicit null counts
as a match. The original and replay digests agree. The revised preparation
and table digests differ. All three split digests agree.

The [automated checks](../tests/test_backfill.py) at `a645603` also cover a
future-only edit, a mislabeled revision, interruptions on the revised read and original replay,
and immutable retry.
Run `devloop tasks verify --task backfill-walkthrough` to repeat them.

</details>

The follow-up at `b2ad61e` also rejected Boolean and floating-point JSON
number types for the version even when the test supplied a matching
digest. Both installed checks still passed.
