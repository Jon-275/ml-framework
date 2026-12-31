# Prepare a CSV and export scores

Suppose your team receives an account file each morning. Before training,
check that each record identifies the right account and that every input
was available when the prediction would have been made.

Use the [source setup](install.md#run-the-examples-from-source). Start at
the repository root with unused workspace paths. Run the steps in the
same shell so the variables keep their values.

## Catch two common errors

```sh
tool=.venv/bin/ml-delivery
w=work/check
d="$w/decisions/renewal-review"
"$tool" --workspace "$w" init --example renewal-review --rows 10
"$tool" --workspace "$w" inspect-data --mapping "$d/fields.json" --input "$d/errors.csv"
```

The example contains ten records. Eight pass. Row 3 repeats an account key
from row 2, and row 5 uses information recorded after prediction time.
A completed inspection can return exit code 0 even when the file has
problems. Read `issues`, `omitted_issues` and the counts before continuing.

```sh
"$tool" --workspace "$w" inspect-data --mapping "$d/fields.json" --input "$d/example.csv"
```

The corrected file has ten valid rows. [Profile the small sample](lab.md#profile-a-ten-row-file)
to see why some summaries are withheld.

## Train on a larger file

Generate 1,500 synthetic accounts in a separate workspace.

```sh
w=work/review
d="$w/decisions/renewal-review"
"$tool" --workspace "$w" init --example renewal-review --rows 1500
"$tool" --workspace "$w" inspect-data --mapping "$d/fields.json" --input "$d/example.csv"
```

Check for 1,500 valid rows, no issues and matching totals. Freeze the
checked input under a unique name. That snapshot lets you reproduce the
run even if the source file changes.

```sh
"$tool" --workspace "$w" freeze-data --mapping "$d/fields.json" --input "$d/example.csv" --snapshot train
"$tool" --workspace "$w" profile-data --snapshot train --task classification
```

If `profile-data` returns `SNAPSHOT_NOT_FOUND`, check the workspace and
snapshot ID. A missing manifest can mean an incomplete snapshot. Preserve
the files for inspection. A damaged manifest or missing data file under a
valid manifest returns `INVALID_INPUT`.

Inspect training coverage, missing features and class counts. Resolve
blockers first. The two commands below fit the model and write a private
export. Stop if the fit fails.

```sh
"$tool" --workspace "$w" run --model "$d/models/renewal.json" --policy "$d/policies/renewal.json" --snapshot train --run-id fit
"$tool" --workspace "$w" export-scores --decision "$d" --run-id fit --destination "$w/export"
```

Open `work/review/export/comparison.md` for the result. In `scores.csv`,
filter `partition` to `validation` to examine the 300 comparison rows.
The file includes all 1,500 observations. Keep `manifest.json` with both
files. If the manifest is missing or incomplete, preserve the partial
export and retry in a new directory.

## Use your own data

Before importing real data, confirm the approved purpose, who can read
the data, how long to keep it and how to dispose of it. Stop if any
decision is missing. Exclude unrelated personal fields.

Copy the generated decision directory into a fresh private workspace
outside the source checkout.
Keep the input file outside that directory. Replace example settings
before running the same inspection with your own `--input` path.

| Check | Action |
| --- | --- |
| Identity | Use a UTF-8 CSV with unique headers. Map the complete key in `fields.json` and the model. Keep identifiers such as `0042` as text. |
| Meaning | Match each feature’s type and unit. The mapping does no currency or unit conversion. Use `score` for classifier output. |
| Timing | Record observation time and feature availability in UTC. A correction received tomorrow cannot inform today’s prediction. |
| Outcome | Allow the full outcome window to close. For a time split, check that labels were known before the next partition began. |
| Totals | Enter the owner’s expected row count and independent totals. A total can fail even when every row passes. |
| Scope | Define the purpose, permitted use, baseline, review rule, output and responsible people. Bind the mapping to the decision for score export. |

Give changed data, time evidence or mappings a new snapshot ID.
The `inspect-data` and `freeze-data` commands require UTF-8 CSV files.

For Parquet, use the separate Python interface
[`ml_adapters.FileSource`](../packages/ml_adapters/src/ml_adapters/snapshots.py).
Store exactly the declared physical fields. Export an incidental pandas
index with `index=False`. If it identifies a record, name it and declare
it as a key first.

[Read a model comparison](models.md) · [User guide](README.md)
