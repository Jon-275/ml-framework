# Review a matched set of predictions

Use independent observations that were unavailable for tuning. This local check
compares two sets of predictions. The operator supplies the training lineage,
feature timing and outcomes. Verify them at source before interpreting the result.

## Repeat on development data

In the development checkout, install with `uv sync --locked`. The calculation needs
only the ml-framework and ml-contracts wheels and their base dependencies. Version
0.1.1 users can access the earlier comparison through `ml_delivery.assessment`.
Use fresh run IDs after changing runtime source. Preserve the previous environment
and matching workspace for replay.

```python
from ml_framework.assessment import compare, example

plan, panel = example()
result = compare(plan, panel)
print(result.rows, result.units, result.gain, result.blockers)
```

This prints `12 6 0.2275 ()` on synthetic probabilities. Run
`uv run --locked python examples/compare_predictions.py` for an expense forecast.
Mean absolute error falls from 5 to 2 USD, but six independent units fall short
of the example minimum of ten. Review the blockers even when gain is positive.
These are illustrative inputs and policy settings.

Use stable pseudonymous keys. Each entity, cutoff and outcome instant must be
unique even across alternate keys or offsets. Supply timezone-aware ISO timestamps
at microsecond precision or coarser, with whole-minute offsets.
Correct previously accepted ambiguous plans
at the source and freeze under new identities. Preserve original records.
The calculation accepts scores from any model or rule, writes nothing and issues
no audit seal. Keep reserved outcomes out of this repeatable workflow.

## Seal a reserved panel once

With delivery installed, start with the synthetic classification example.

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

Save the plan digest before fitting. Produce predictions separately. Supply a JSON
array with one key, actual outcome, candidate prediction and reference prediction
per frozen observation. Use `mae` with the measurement unit for numeric targets or
`brier` with `probability` for binary outcomes. Substitute the returned digests.

```sh
ml-delivery --workspace trial evaluate --plan "$plan_digest" --panel panel.json
ml-delivery --workspace trial inspect --candidate "$result_digest"
```

The example has 12 observations but only six independent entities. Each entity
gets equal weight. Gain is the reference loss minus candidate loss. The lower
bound is the fifth percentile of paired resamples of entities. A missing required
group, inadequate sample or inconclusive gain prevents a positive assessment.
Incomplete panels are refused. There are no silent exclusions.

The local audit consumes the panel once in this workspace. Preserve the original
files for independent replay in a fresh workspace. An interrupted evaluation
can consume the panel without producing a report. Record the incident and use
a fresh audit cohort. File permissions and reviewer independence remain the
operator's responsibility. This tool cannot detect fitting outside the workspace.
