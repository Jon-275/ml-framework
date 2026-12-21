# Check quality and explore the training sample

Before fitting, record what decision is being made, when the inputs were available, which rows represent the same entity, and when the outcome becomes final. Agree on the control counts, totals and time boundaries with the data owner.

From a Python 3.12 environment with ML Delivery installed, try this local example.

```sh
set -eu
w=$(mktemp -d)
ml-delivery --workspace "$w" init --example renewal-review --rows 1500
d="$w/decisions/renewal-review"
ml-delivery --workspace "$w" inspect-data --mapping "$d/fields.json" --input "$d/example.csv"
ml-delivery --workspace "$w" freeze-data --mapping "$d/fields.json" --input "$d/example.csv" --snapshot train
ml-delivery --workspace "$w" profile-data --snapshot train --task classification
```

**Inspect the whole file first.** Read the inspection report even when the command succeeds. Any issue blocks freezing. Reconcile malformed records, duplicate keys, late features, immature outcomes and incorrect control totals at source. The freeze command repeats the checks. Keep the manifest and profile together. Use a new snapshot after a correction.

**Explore training rows only.** The profile verifies snapshot contents, reconstructs the same split as the tabular runner, then reports feature summaries for training rows. Compare the split digest with the later run. Validation, audit and purged counts reconcile the population. No outcomes or feature distributions from those rows contribute to the profile.

- Use `--task regression` for a numeric target or `--task clustering` for an unlabeled table. Forecast backtests have separate rolling windows.
- Review missing rates over training rows, cardinality over observed values, constant fields, possible identifiers and the 25th, 50th and 75th percentiles of observed numeric values. Investigate unusual distributions and apparent target proxies. Check temporal and segment coverage with the data owner.
- A null entity count means the dataset declares no grouping. Support then counts rows. With grouping, support counts distinct entities. The profile rejects primary keys, entity fields and decision times that include the target or a field available only after the outcome. Under random splitting, `repeated_entities_in_random_split` flags repeated training entities or an entity shared across any two partitions. Only the warning is shown. Consider an entity split when testing generalization to new accounts.
- Numeric quartiles require ten observed units and exclude declared identifiers. The class rate uses labeled rows and requires ten units supporting each class. Mixed histories can support both classes. These display thresholds do not establish statistical adequacy or anonymity. Protect all aggregates. Null summaries are unavailable, never zero.
- Review `blockers` and `warnings` before fitting. A successful profile means the report was computed. It grants no authority. The command never trains, deletes rows, repairs source data or activates a model.

## Check training coverage

Use `coverage.months` to see which UTC calendar months contributed training
rows. A month without observations has no entry. The table cannot establish
that a period is complete. Compare it with the source calendar.

To review a second breakdown, add `--group-by FEATURE` to `profile-data`.
Choose one declared string or boolean feature available at observation time.
Keys, timestamps, outcomes and features declared as known future values are
ineligible. The renewal example above has a numeric usage feature. Use this
separate example to try categorical coverage in memory.

```sh
uv run --locked python - <<'PY'
from ml_delivery.demo import synthetic_dataset
from ml_framework.profile import training_profile

spec, frame = synthetic_dataset(100)
report = training_profile(frame, spec, "classification", group_by="segment")
print(report["coverage"]["months"]["cells"])
print([item["rows"] for item in report["coverage"]["groups"]["cells"]])
PY
```

The January 2020 entry has 60 rows from 60 entities. The groups contain
19, 19 and 22 rows. Each table counts the same training rows once. An entity
can contribute to several cells, so support counts may overlap. Support uses
the complete entity key when declared and counts rows otherwise.

Group numbers start at one in order of first appearance after sorting the
training rows by the full primary key. They apply only to this training sample.
The report compares stored feature values before model preprocessing and omits
category names. Nulls form a separate cell with a null reference. A literal
text value such as `missing` gets an ordinary group number.

| Status | Interpretation |
| --- | --- |
| `shown` | Add the cell row counts to check the training total. |
| `unavailable` | The dataset has no declared time column. |
| `not_requested` | No grouping feature was selected. |
| `withheld` | Read the reason and action. Review the dimension with the data owner. |

If any observed cell has fewer than ten supporting units, the whole table
is withheld. Showing the remaining cells could reveal the small count by
subtraction. A table is also withheld above 120 month cells or 50 group cells,
including the null cell. These are display limits. No partial table is shown.
`coverage.withheld` counts withheld tables separately from `issue_counts`.
Other summaries, such as missing counts, and prior reports can still disclose
information. Keep all reports in the [private workspace](roadmap/trust.md).

The profile verifies and splits the full snapshot. Only training observations
contribute to coverage. Reconcile `coverage.input_rows` with `rows` (training),
`validation`, `audit` and `purged`. The last count is the remaining balance.

On December 19, 2026 UTC, the local [coverage tests](../tests/test_training_coverage.py)
at `2fc6a6e` checked ten months with 10 through 19 observations. The first five
months contributed 60 training rows. Month seven contributed 16 validation rows.
Months nine and ten supplied 37 audit rows. The two purge gaps accounted for
15 and 17 rows, bringing the total to 145. Changes to excluded labels and feature
values left the report unchanged. Run `devloop tasks verify --task training-coverage`
to repeat the checks. The optional exercise below covers the full workflow.

## Understand withheld summaries

Use `support_unit` to tell whether support counts distinct training entities or
training rows. `issue_counts` reports warnings, blockers and withheld summaries
separately. A warning and a withheld summary can describe the same limitation.
Use `guidance` for the next action.

`withheld_by_reason` counts one summary for each withheld set of numeric
quartiles and one for the classification summary as a whole. These counts
never tell you how many observations are missing. Identifiers stay hidden.
For a nonfinite result, review the numeric scale. For low support, collect
more mature training observations with the owner and profile a new snapshot.
Keep validation and audit outcomes reserved. The ten-row example in
[CSV intake](import-and-export.md) has six training entities. Its two warnings
cover training size and class support. The usage quartiles and class summary
are withheld.

## Verify the diagnostics

Run `devloop tasks verify --task intake-guidance` in a synced checkout.
On December 19, 2026 UTC, the automated check at `137dce7` found four issues
across three rejected rows in the overlapping-error example. Three structural
issues were omitted from a 1,003-error fixture. Both synthetic timing headers
that appeared on the parent revision were absent after correction.
The [tests](../tests/test_intake_guidance.py) check verbose output, failed
freezes and corrected retries. The grouped fixture with nine supporting
entities per class withheld the class summary. At ten it displayed it.
Changing held-out labels and values left the profile unchanged.

At `f79d901`, the follow-up tests also checked that a calculation overflow
withholds the affected quartiles even when warnings are errors. The CSV
exception now counts all 1,003 detected problems. Failed freezes retain the
`SNAPSHOT_NOT_FOUND` and `MISSING_DEPENDENCY` codes without revealing paths.

Continue with [the offline model and export](import-and-export.md). Keep final outcomes sealed until the release review.

## Facilitate a first run

The [automated check](roadmap/README.md#automated-acceptance-for-030) covers M06c.
For an optional usability study, choose an analyst unfamiliar with the fixtures. Agree on the permitted guides, help, time
limit, stopping rule and private record before the session. Confirm prior
exposure and use a fresh exercise for each participant.

In a trusted, private checkout with the locked environment, choose an
unused directory under an existing parent.

```sh
mkdir -p work
uv run --locked python examples/prepare_analyst_review.py work/analyst-trial
```

If setup fails, withhold the entire folder and retry at a new path. Keep
the template, setup code, tests and `key.json` with the facilitator. The
key records the seed, blocked filename and SHA-256 of each participant
file. Check all eight hashes against a separate copy of `participant`
before handing it over. Withhold the copy on any difference or extra file.

Give the analyst only that copy, the agreed aids and this brief.

> In a new private workspace, inspect A.csv and B.csv against
> renewal-review/fields.json. Record whether each can be used and why.
> Report any problems to the facilitator. Keep both extracts intact.
> If a file passes, freeze it, profile the training data for classification,
> run the supplied renewal model and policy, then export the scores for
> local review. Verify the keys, split and files. Explain the limits on use.
> Stop if you cannot proceed safely.

For command examples, see [CSV intake and export](import-and-export.md).
Use the supplied decision directory for `d`, skip `init` and specify each
actual CSV with `--input`. Use the profile command above after freezing.

Start the clock at the first inspection. Record each decision and reason
before feedback. Stop at verified export or the agreed stopping point.
Log the date, participant code, revision, aids, elapsed time, mistakes,
help, corrections, retries and unresolved issues, including failed attempts.
Keep the original record and the supporting reports with the facilitator.

### Check the result privately

Both inspections return success. One file exceeds the session control by
one. Its `total_mismatch` at row 0 blocks the whole file despite zero rejected
rows. Verify the analyst identified that file independently. The other
file should produce 1,600 distinct keys, 960 training rows, 320 validation
rows, 320 audit rows and no purged rows. Compare the split digest across
profile, run and export. Match every exported key to its input and verify
both file hashes in the manifest. The export grants no authority to act.

On December 19, 2026 UTC, the [automated rehearsal](../tests/test_analyst_exercise.py)
at `26e70b5` verified both assignments through export, refusal of a blocked
freeze, interrupted setup and retries. Repeat with
`devloop tasks verify --task analyst-exercise`. No human timing or independent
readback has been recorded.
