# Operate a local workspace

Use a private directory on a local filesystem with one trusted operator.
Keep one writer per workspace. Treat model files, exports, logs and account
keys as sensitive. Load only verified models produced in this workspace.
Loading a model can execute code. Never open downloaded or cross-workspace
joblib files with a model loader, even if the checksum matches.

## Know what to retain

| Record | What it lets you check |
| --- | --- |
| `snapshots/` | The data and preparation details used for each run. |
| `artifacts/` | The exact fitted model and reference. |
| `control.sqlite` and its journal files | Attempts, approvals, model selections and completed operations. |
| `analytics.duckdb` | Saved inputs and scored rows for the demonstration. |
| Export directory and manifest | The delivered scores and the comparison that accompanies them. |

Back up the **whole workspace** with writers stopped. Keep the matching
software, configuration and dependency lock with the backup. Test recovery
on a separate copy. Copying one database alone can separate a run from
the evidence that identifies it.

## Move from a result to a decision

1. Check the run state, comparison, validation counts, exclusions and
   warnings. A failed data check takes priority over a favorable score.
2. Freeze the exact baseline and obtain review of the model, purpose,
   input contract and comparison policy. A draft can train and report.
3. For a tabular model requiring a reserved evaluation, choose the
   `active` lifecycle before fitting. Validation and the reserved comparison
   must both pass. A losing reserved comparison consumes those observations.
   Do not keep trying alternatives on the same outcomes.
4. Read the active model from the registry. The lifecycle setting requests
   checks. Only the registry identifies the selected artifact.
5. Score a fresh batch. Verify its input keys, model identity, row count
   and prediction digest before handing it to another system. Local
   approval gives no permission to contact customers.

## Monitor predictions as outcomes arrive

Use a consistent population, positive event and prediction horizon.
Match outcomes by the complete observation key and scoring instant.
Separate open windows from mature windows with missing outcomes. Report
both counts before interpreting error.

A change in the score distribution can signal a shift in the inputs.
To check calibration, compare the mean predicted probability in each band
with the fraction of matched outcomes that were positive. Monitor the
[number and independence of observations](compare.md#account-for-repeated-observations)
as well. A large account can contribute many rows.

Run this example in the [project environment](install.md#run-the-examples-from-source).

```python
from datetime import UTC, datetime, timedelta
from ml_framework.monitoring import Observation, Outcome, summarize

start = datetime(2026, 1, 1, tzinfo=UTC)
end = start + timedelta(days=1)
rows = (Observation(key="a", scored_at=start, score=0.2, mature_at=end),)
labels = (Outcome(key="a", scored_at=start, recorded_at=end, actual=1),)
report = summarize(rows, labels, as_of=end)
print(report.matched, round(report.brier, 2), report.bands[1].observed_rate)
```

Expect `1 0.64 1.0`. The event occurred, so the squared error is
$(0.2-1)^2=0.64$. One observation is too little to judge calibration.
Check label completeness, source changes and score bands before deciding
whether to retrain.

## Recover after an interruption

| Symptom | First action |
| --- | --- |
| A run stopped | Check `status` using the original workspace and run ID. Reuse the ID only for identical inputs. |
| An assessment export is missing | [Recover the saved report](audit.md#recover-a-missing-report) with its original identifier. |
| An acknowledgement is missing | Inspect the destination and receipt before retrying. Deduplicate notifications by notice ID. |
| A digest, scope or approval differs | Suspend use. Preserve the failed copy and restore the complete verified backup in isolation. |
| No verified model is available | Return to manual review until a qualified model is available. |

## Test recovery without a live destination

From the source checkout, choose an unused directory and run

```sh
.venv/bin/python -m ml_delivery.staging_demo work/operations-example
```

The simulation stages synthetic forecasts, changes a model artifact and
checks recovery. Expect `simulated` to be true, `generation` to be 3 and
`restored_run` to be `first`. The elapsed time varies. The exercise
checks a local sequence of actions and leaves its workspace for inspection.

[User guide](README.md) · [First model](../README.md)
