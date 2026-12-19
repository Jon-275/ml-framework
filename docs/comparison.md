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

## Check a development result again

On the 0.2 development branch, keep the result digest separately from the inputs.
For the synthetic example above, use the value recorded by the earlier release.

```python
from ml_framework.assessment import inspect_report

expected = "eca989ae037fd44be17a0d73303b9ceb09d41d6003d2e1fe3ddbd644ec35e482"
checked = inspect_report(plan, panel, expected)
print(checked.gain, checked.blockers)
```

Expect `0.2275 ()`. The engine revalidates the plan and complete panel and recomputes
the report, including the uncertainty bound and blockers. A changed digest raises
`ValueError`. Check the original inputs, versions and saved digest before proceeding.
This same-engine replay checks consistency. It cannot establish the origin of the inputs,
verify a seal or grant release authority.

## Check what a gain means

Run this example with the two development wheels. The [engine](../packages/ml_framework/src/ml_framework/evidence.py)
derives a [versioned description](../packages/ml_contracts/src/ml_contracts/evidence_descriptor.py)
in memory. Existing receipts keep their original digests.

```python
from ml_framework.assessment import example
from ml_framework.evidence import describe_panel

plan, panel = example()
expected = "eca989ae037fd44be17a0d73303b9ceb09d41d6003d2e1fe3ddbd644ec35e482"
detail = describe_panel(plan, panel, expected)
print(detail.weight, detail.sampling, detail.score_unit, detail.excluded_draws)
```

Expect `entity entity squared probability 0`. Each of six entities counts equally
and each bootstrap draw samples whole entities. All 1,000 draws contribute.
The Brier gain of 0.2275 is reference loss minus candidate loss. The 12 observations
have horizons of one to twelve days. `lead_us` gives the UTC elapsed range in
microseconds. See the [sampling rules](roadmap/sampling.md) before interpreting a bound.

Use `detail.require_match(other)` on two freshly checked development panels.
This requires matching training identities, cutoff, review time, snapshot, assignments,
observation times, outcomes, reference predictions and study design. Candidate predictions may differ. Treat descriptors
as metadata. A saved descriptor alone cannot verify a result or establish independence.

For promotion evidence, call `describe_promotion(policy, candidate, reference, decision)`
with both evaluations and the actual decision. Supply `sampling`, `usable`, `unit` and
`horizon_days` only from verified records where applicable. Unknown counts stay
unavailable. A missing gain has no interval to describe. Row losses, whole-panel
ranking and equal-series forecast errors answer different questions. Check
`weight`, `sampling`, `direction`, `interval`, `alpha`, `events` and `zero_scale_series`.
A forecast evaluation window alone cannot establish the individual horizons.
Keep upstream exclusions and reserved audit rows separate from scored observations.

On December 19, 2026 UTC, local M10a checks at `9e145e3` reproduced the example,
preserved both historical digest fixtures and refused a one-microsecond change to
an interior horizon. Run `devloop tasks verify --task evidence-descriptor` for the
[readback tests](../tests/test_evidence_descriptor.py) and export checks.

## Seal a reserved panel once

From the synced checkout root run `. .venv/bin/activate` in your shell.
Keep that shell open. Start with the synthetic classification example.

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
`brier` with `probability` for binary outcomes. Run the next commands one at a time.
Set `plan_digest` to the `plan` value from `freeze-plan`. After `evaluate`, set
`result_digest` to its `candidate` value before running `inspect` and `report`.

```sh
ml-delivery --workspace trial evaluate --plan "$plan_digest" --panel panel.json
ml-delivery --workspace trial inspect --candidate "$result_digest"
ml-delivery --workspace trial report --candidate "$result_digest"
```

The delivery command calls `ml_delivery.assessment.inspect_result(workspace, digest)`.
It reads the saved report and plan and checks the exact observation claims for that pair.
It does not rerun the calculation. A missing or incomplete seal stops inspection.
Keep the evidence for review and follow the [local access policy](roadmap/trust.md).

The example has 12 observations but only six independent entities. Each entity
gets equal weight. Gain is the reference loss minus candidate loss. The lower
bound is the fifth percentile of paired resamples of entities. A missing required
group, inadequate sample or inconclusive gain prevents a positive assessment.
Incomplete panels are refused. There are no silent exclusions.

### Recover a missing audit report

If the report export is missing, `inspect` exits with code 2 and reports
`IO_ERROR`. Keep the plan digest outside the workspace. For a lost export
or interrupted evaluation, stop other writers and copy the entire workspace. Use the
same software and the original plan digest. Activate the environment with
`. .venv/bin/activate` from the synced checkout root. Then change to the
directory containing the copy of `trial/` and run

```sh
ml-delivery --workspace trial recover-assessment --plan "$plan_digest"
```

The Python call is `ml_delivery.assessment.recover(workspace, plan_id)`.
Both return the original assessment after checking the frozen plan, all
observation claims and the result identity. New seals include the exact report
bytes and checksum in the same transaction. A retry restores a missing export
or accepts an identical file. It never scores the panel again.

If recovery refuses, preserve all files. A missing or conflicting seal needs
investigation. Restore the complete matching software and post-seal backup in
a separate directory. Older 1.0 seals require their original export. If that
file is lost, the observations remain spent and the result is unavailable.
Use a fresh cohort for the next assessment. The operator controls permissions
and reviewer independence. The tool cannot detect fitting elsewhere.

Add `--previous "$prior_digest"` to the report command to read two sealed histories.
Both checks must pass before output. A different reference, weighting, horizon mix,
group requirement or threshold blocks joint display. Review each receipt separately
if the designs differ. Separate panels cannot establish a paired improvement.
Never evaluate consumed observations again to restore a missing seal.

## Check for harm within groups

Use the development engine's [group checks](../packages/ml_framework/src/ml_framework/group_assessment.py)
before relying on a favorable average. Before fitting, freeze the plan and
retain the digest of a `GroupPolicy` containing that plan's digest, a justified
independence assumption and one loss increase limit per required group. Use
the metric's units. A zero limit permits no observed increase.

Use `describe_groups(plan, rows)` to find missing keys and overlapping units.
Every required or observed group appears. Counts across groups can overlap.
Average within each entity first. Incomplete panels have no overall result.
Confirm independence explicitly only if supported by the design.

For a complete panel supply the original policy, its retained digest, the
independently retained result digest and the actual number of looks to
`review_groups`. Use `ml_delivery.brief.group_brief` to display that review.
A gain equal to the negative limit is allowed. Inadequate support, repeated
looks, a breached limit or an overall blocker withholds the recommendation.
The caller must track looks across workspaces. These descriptive checks
cannot establish separate group effects or permit activation.

In the [60-entity example](../tests/test_group_assessment.py), average Brier
loss falls by 0.15 but rises by 0.75 for six entities. With a zero limit,
keep the reference. Preserve the original assessment unchanged.
