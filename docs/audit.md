# Save and recover a final assessment

Use this workflow when a reviewer needs to inspect the exact result
that supported a decision. For development comparisons, use
[repeatable calculations](compare.md) instead. Keep the reserved outcomes
closed until the model, baseline and evaluation rules are fixed.

## Freeze the evaluation rules

Use the [source setup](install.md#run-the-examples-from-source).
From the repository root, activate the environment with `. .venv/bin/activate`.
Choose a location where `review` does not exist. Stay in the same shell.

The example creates two synthetic files. `plan.json` defines the population,
times, metric, reference and thresholds. `panel.json` contains one actual
outcome and two predictions for each observation.

```sh
mkdir review
cd review
python - <<'PY'
import json
from pathlib import Path
from ml_delivery.assessment import example
plan, panel = example()
Path("plan.json").write_text(plan.model_dump_json(indent=2))
Path("panel.json").write_text(json.dumps([row.model_dump() for row in panel]))
PY
ml-delivery --workspace trial freeze-plan --input plan.json
```

Copy the returned `plan` value into `plan_digest='paste-the-value-here'`.
Keep a separate trusted copy of this identifier. For real work, register
the rules before fitting and keep outcomes separate until review.

## Evaluate once and inspect the result

Run the next commands **one line at a time**. After `evaluate`, copy
the returned `candidate` value into `result_digest='paste-the-value-here'`
before running the other two commands.

```sh
ml-delivery --workspace trial evaluate --plan "$plan_digest" --panel panel.json
ml-delivery --workspace trial inspect --candidate "$result_digest"
ml-delivery --workspace trial report --candidate "$result_digest"
```

Expect all 12 observations and six independent entities. The
[Brier gain](compare.md#measure-probability-error) is 0.2275.
Verify the population, required groups, units and blockers before
sharing a conclusion. A duplicate or missing observation invalidates
the comparison.

Evaluation records the result and which observations it used. Inspection
reads the saved result and checks those records. Running the evaluation
again to pick a more favorable result would defeat the purpose of the audit.

## Recover a missing report

If `inspect` returns `IO_ERROR` because the export is missing, stop all
writers and copy the full workspace. Use the same environment in the
directory containing the copy of `trial`. Supply the original evaluation
identifier.

```sh
ml-delivery --workspace trial recover-assessment --plan "$plan_digest"
```

Recovery checks the saved evidence and restores the recorded report
without scoring the panel again. Repeat `inspect` and compare the result
identifier with your independent copy. If the evidence is missing or
conflicts, preserve the workspace and keep the decision on hold.

[Monitor a model](operations.md) · [User guide](README.md)
