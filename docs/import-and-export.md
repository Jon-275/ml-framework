# Review local data and export a classifier run

Install the workspace with `uv sync --locked` and activate its environment with
`source .venv/bin/activate`. Installed ML Delivery distributions also expose the
same commands. Use a private, empty workspace for each exercise.

For a Python check of owner-supplied units, revisions and totals across CSV and
DuckDB, see [source reconciliation](source-reconciliation.md). Its
[batch workflow](source-reconciliation.md#freeze-a-table-in-batches) saves a source
snapshot. Use the commands below for mapped decisions and score export.

## Check ten rows first

```sh
w=work/check
ml-delivery --workspace "$w" init --example renewal-review
d="$w/decisions/renewal-review"
ml-delivery --workspace "$w" plan --decision "$d"
ml-delivery --workspace "$w" inspect-data --mapping "$d/fields.json" --input "$d/errors.csv"
ml-delivery --workspace "$w" inspect-data --mapping "$d/fields.json" --input "$d/example.csv"
ml-delivery --workspace "$w" freeze-data --mapping "$d/fields.json" --input "$d/example.csv" --snapshot checked
```

The draft has no owners or authority to deploy. Planning reads local JSON and
lists the remaining requirements. It does not verify a baseline, run a model
or create a schedule.

The first inspection flags row 3 for a duplicate account and row 5 for a
feature recorded too late. Eight rows pass their individual checks. Inspection
returns a report even for invalid files. Check `issues` before proceeding.
A row number of zero means the issue affects the file. If the CSV structure
is invalid, the row count is unknown. Freezing blocks the whole file until all
issues are resolved. The corrected file has ten distinct keys. Use those ten
rows to test data handling only.

## Correct a failed inspection

Read `issues` even when inspection exits successfully. Use the row references
in the original file before sorting it. Keep the report in the private workspace.

| Report | What to do |
| --- | --- |
| `duplicate_key` | Compare `row` with `first_row`. Reconcile every part of the key with the source owner. The first record can have its own errors. |
| `late_feature` | Obtain the value known at observation time. |
| `immature_label` | Wait for the full outcome horizon. If the outcome became final after the cutoff, request a later approved extract. |
| `train_label_too_late` or `validation_label_too_late` | Review the gap before the next partition. The outcome must be final by its start. Keep the recorded times intact. |
| `count_mismatch` or `total_mismatch` | Reconcile the full source with the owner’s independent records. A file check can fail with zero rejected rows. |
| `INVALID_CONTRACT` for units | Check the indicated mapping entries. Match any declared feature unit and use UTC for timestamps. Confirm physical units with the owner. The engine cannot infer them from amounts. |

Row 0 refers to the file and row 1 to the header. Blank records take a position.
A quoted newline inside a value stays in the same record. Mapping paths start
at index zero, so `fields[2].unit` refers to the third field. A mapping error
can stop inspection before any CSV record is read. It returns exit code 2 and
one error on standard error. A completed inspection returns exit code 0.

`issue_counts` groups listed problems by code. One record can have several
problems and contributes at most once to `rejected_rows`. A structural error
leaves the input count unknown. The parser lists up to 1,000 structural
problems. `omitted_issues` counts further problems it detected. The marker
`CSV_TOO_MANY_ISSUES` is separate from both counts. Parsing can stop early.
Time checks across partitions wait for a clean file and matching controls.

Timing diagnostics now identify `mature_at` and `fields[i].available_at` in
the mapping. Update readers that matched raw timing headers such as `Mature`.
After corrections, inspect again and freeze only when the issue list is empty.
Preserve prior snapshots and choose a new ID for changed inputs.

## Compare a model using a larger synthetic example

```sh
w=work/review
d="$w/decisions/renewal-review"
ml-delivery --workspace "$w" init --example renewal-review --rows 1500
ml-delivery --workspace "$w" freeze-data --input "$d/example.csv" --mapping "$d/fields.json" --snapshot train
ml-delivery --workspace "$w" run --model "$d/models/renewal.json" --policy "$d/policies/renewal.json" --snapshot train --run-id fit
ml-delivery --workspace "$w" export-scores --decision "$d" --run-id fit --destination "$w/export"
```

Read `export/comparison.md` for the validation result. The example predicts
renewal using a one-day horizon. A higher score means a higher estimated
likelihood of renewal. Scores have no calibration claim. The CSV includes all
1,500 historical observations, including training data. Each row has the
original key as a JSON array, observation time, horizon, unit, model version,
run ID and reason code indicating which side of the score threshold it fell
on. The code explains the assigned class. It cannot establish a causal effect.

Filter the new `partition` column to `validation` when checking the reported comparison.
For this example, the 1,500 rows include 900 `train`, 300 `validation`, 300 `audit`
and zero `purged` rows. Training rows contributed to the fit. Reserve audit outcomes
for a separate final assessment. When outcome windows cross a temporal boundary,
the splitter can exclude affected rows from all three partitions. These rows remain
in the CSV as `purged`. The export checks the split digest, counts and full keys
before writing. The manifest includes the split digest and all four counts.

The report compares the candidate with a constant score derived from the training
class frequency. It shows the preferred metric direction, policy threshold, recorded
gain and confidence bound when available, and the reason for the decision. Earlier
runs may have counted rows as units even when accounts recur. Check the original
method before using those counts. See [gain definitions](comparison.md#check-what-a-gain-means). A favorable comparison still requires a separate
review against the operating rule. Keep customer actions disabled.

The export checks the input manifest, model, comparison policy and persisted
predictions, including all row keys. The manifest records file digests. Treat
a directory without a complete manifest as an interrupted export. Choose a
new destination for any retry. Protect both the workspace and exported files
as sensitive data.

## Map a local CSV

1. Keep the source outside the decision folder. Start with the example and
   edit the dataset in the model and in `fields.json` together. Use string
   types for identifiers with leading zeros. The mapping names each source
   header, its target column and the physical unit. No unit conversion occurs.
   The output key must equal the dataset primary key. Use `score` as the
   classifier output unit.
2. Use UTF-8 CSV with unique headers. Supply UTC timestamps such as
   `2025-01-31T10:00:00Z`. Each feature needs an availability column. Features
   can share that column when the evidence applies to all of them. Each value
   must be known by observation time. The outcome maturity column must cover
   the entire horizon and fall on or before the file cutoff. For temporal
   splits, training labels must be known by the first validation observation.
   Validation labels must be known by the first test observation. The check
   uses the runner's actual partitions after the label purge. It runs only
   after all individual rows and control totals pass.
3. Enter the expected row count and any independent numeric control totals
   from the data owner. Control totals are plain decimal strings. Set the
   source version and transformation revision. Reordering rows is safe.
   Keep the mapping beside the decision and output records. The snapshot
   binds their digests before training. Changes to data, timing evidence,
   mapping, decision or output require a new snapshot ID. Standalone
   mappings without a decision can freeze data but cannot support export.
4. Adjust the decision purpose, restrictions, model, policy, output and
   operating responsibilities before using your own data. This offline
   workflow does not establish permission to act on results.
