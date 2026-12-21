# Decide what an experiment can show

A model can predict an outcome more accurately without changing that
outcome. Use a [predictive comparison](inference.md) to assess forecasts.
To ask whether an action changes results, first document who could receive
the action and how it was assigned.

## Check a predictive gain

The engine's synthetic assessment scores the same 12 outcomes twice for
six entities. The reference always predicts 0.5. The candidate assigns
0.85 to each observed positive and 0.15 to each negative. Mean squared
probability error (Brier score) falls from 0.25 to 0.0225. The gain is
0.2275 points even though nobody was assigned an intervention.

| Rows | Entities | Reference | Candidate | Gain | Treatment effect |
| --- | --- | --- | --- | --- | --- |
| 12 | 6 | 0.25 | 0.0225 | 0.2275 | Withheld |

The assessment reports prediction errors and gain. It has no field for a
treatment effect. A positive lower bound or an empty blocker list cannot
show that contacting a customer changes their behavior.

## Review a proposed experiment

Limit this protocol to complete randomization. Fix two nonempty arm
sizes and give every allocation of those sizes the same probability.
Keep enrollment decisions separate from assignment. A score cutoff,
observed behavior or a propensity model alone cannot establish assignment
by chance. Before assignment, the study owner must freeze the following
details.

1. Define the eligible population, enrollment time, unit ID and exclusions.
   Keep the original roster and counts by reason. State which population
   the result can describe.
2. Specify the action, comparison condition and delivery rules. Record the
   randomization mechanism, allocation probabilities and assignment time.
   Preserve the original allocation separately from actual delivery.
   Every eligible unit must have a positive chance of either assignment.
   Verify the assignment log against the frozen roster before scoring.
3. Choose one outcome, unit of measure, observation window, maturity rule
   and review time. Define the target as the average change caused by
   assignment across the eligible roster. Compare the assigned action
   mean minus the assigned control mean. Keep each unit in its assigned
   arm even if it never received the action.
4. Check whether one assignment can change another unit’s outcome. Shared
   customers or a fixed staff budget can create spillovers. Withhold the
   comparison if that risk remains unresolved. A grouped design needs its
   own assignment and uncertainty rules.
5. Require one mature outcome per assigned unit. Reconcile assigned,
   delivered, missing, immature, repeated and unexpected records by arm.
   Keep unmatched records separately. Retain every discrepancy and stop
   on any unresolved mismatch. Never drop a unit or treat missing as zero.

For a real study, require independent review of the design, source records,
uncertainty method and [one final comparison](inference.md) before making
a claim. Existing prediction intervals do not apply. If assignment,
overlap or measurement cannot be verified, keep descriptive counts with
the reasons for withholding. Start a new protocol for a revised design.
The framework currently provides no causal estimator.

## Reproduce the reporting check

From the repository root with Python 3.12 after `uv sync --locked`, run
the [synthetic checks](../../tests/test_experiment_protocol.py).

```sh
uv run --locked python -m pytest -q tests/test_experiment_protocol.py tests/test_paired_inference.py tests/test_assessment_engine.py
```

Expect the gain above and no effect field in the original or replayed
assessment. If the numbers or fields differ, withhold the report and
compare the original predictions, plan and result digest before retrying.

On December 19, 2026 UTC, the local engineering review reproduced
0.2275 from the synthetic assessment above. All 29 focused tests passed.
Reordering preserved the receipt. Setting each candidate score to its
reference erased the gain and failed replay against the original digest.
Validation rejected an added treatment effect. The example supports a
predictive comparison only.

## Frozen arithmetic exercise for M12b

Use eight synthetic units A through H, all eligible at time zero. Assign
exactly four to the action uniformly from all four-unit subsets and the
rest to control. Each unit has probability 1/2 in each arm. Enumerate
every allocation. There is no delivery failure or interaction between
units. Measure points once at the end of day seven. All outcomes mature
then. Use these two separate checks with exact integer or fraction arithmetic.

| Scenario | Control outcomes A through H | Action outcomes A through H | Mean change |
| --- | --- | --- | --- |
| Constant increase | 1, 2, 3, 4, 5, 6, 7, 8 | 3, 4, 5, 6, 7, 8, 9, 10 | +2 |
| No change | 1, 2, 3, 4, 5, 6, 7, 8 | 1, 2, 3, 4, 5, 6, 7, 8 | 0 |

Both possible outcomes are known only in this exercise. Compute the mean
within-unit change directly. Independently, for each allocation, reveal
only the assigned outcome per unit and compare the two arm means. Average
the contrasts across all 70 equally likely allocations. Require exact
agreement with the known change in both cases. Retain the range and every
allocation, including imbalanced results. A single allocation can give a
nonzero contrast even under no change. This checks arithmetic only.

## M12b decision

**Keep causal output unavailable.** The synthetic example has a known
allocation rule and complete outcomes. No real assignment record or
reviewed uncertainty procedure accompanies it. Keep the existing
predictive assessment. Reconsider a separate estimator only when a study
owner supplies a prospective protocol, verifiable assignment records,
an interference review and an independently checked analysis plan.

The [allocation ledger](../../tests/fixtures/randomized-contrast.csv) lists
the four assigned units in each arm and the two contrasts in points.
For each allocation, add the control outcomes of the four units assigned
to the action. Call that sum S. The full control total is 36, so the
no-change contrast is S/4 − (36 − S)/4. Adding two points to every action
outcome raises that contrast by two.

| Scenario | Allocations | Negative | Zero | Positive | Mean | Minimum | Maximum |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant increase | 70 | 7 | 5 | 58 | 2 | -2 | 6 |
| No change | 70 | 31 | 8 | 31 | 0 | -4 | 4 |

Every unit appears in each arm 35 times. With A through D assigned to
the action, their mean is 4.5 in the first scenario. The control mean
is 6.5. This gives a contrast of −2 even though the change for every
unit is +2. In the second scenario, 31 allocations give a positive
contrast despite zero change. These ranges describe the allocations.
They are not confidence intervals.

### Verify the decision

Use the same locked environment as above. The [test](../../tests/test_randomized_contrast.py)
enumerates the four-unit subsets and reads only the assigned outcome for
each unit when comparing arms.

```sh
uv run --locked python -m pytest -q tests/test_randomized_contrast.py tests/test_experiment_protocol.py
```

Check that both mean contrasts match the known changes exactly. If any
row differs, withhold the exercise, preserve the discrepancy and reconcile
the original allocation and outcome table. Never replace a failed
allocation with a new one.

On December 19, 2026 UTC, the local engineering review matched all 70
ledger rows for each scenario with no exclusions. The means agreed
exactly. All six focused tests passed. Checks rejected invalid assignments,
incomplete or early observations and added treatment fields. The decision
applies to framework support. No field study was performed.
