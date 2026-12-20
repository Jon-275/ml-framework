# Three reference studies

The original specifications use synthetic inputs. See the
[public extracts and five weekly decisions](public-inputs.md) for M25b. Before a field trial, a consumer owner must
approve the population, data access and decision thresholds. Keep customer and ledger data
in the consumer’s environment.

## Application dependencies

On December 19, 2026 UTC, the project owner directed the project to
consider all three dependencies complete. This closes M25c, M26c and
M27c for roadmap sequencing. The owner accepted progression to M28c.
The records below describe what was available at the decision and what
remains outside the evidence.

| Decision | Existing evidence | Original field scope retained for any future adoption |
| --- | --- | --- |
| M25c · GTM | [Weekly public replay](public-inputs.md) and [consumer upgrade rehearsal](upgrade.md) | Reproduce mature weeks against the real incumbent at fixed capacity, review selection bias, verify both job registrations and restore the old lock. Obtain a use or hold decision. |
| M26c · Finance | [Ledger check](#m26b--independent-ledger-check) and [paired scenarios](simulation.md) | Reconcile an authorized close, vintages and horizons. Separate simulated paths from observed forecasts and obtain a finance decision. Keep the ledger unchanged. |
| M27c · Statistics | [Unequal histories](#m27b--reproduce-the-unequal-history-study) and [sampling policy](sampling.md) | Have an independent analyst replicate an authorized frozen study from its protocol, reconcile discrepancies and record exclusions, deviations and limits of inference. |

No new independent pilot results, signatures or permissions were supplied
with this decision. Keep the existing business processes in place. The
register uses `review` evidence for these closures and reserves `pilot`
for independent readback. Check the original held rows at `5b9a370`.

## M25a · Which opportunities progress within 30 days?

At each weekly cutoff, freeze the list of eligible opportunities, their account IDs,
the rule currently used by the team, both scores and the number of available review slots.
Use only scores available at the cutoff. A slot represents one opportunity. Break equal
scores by a stable opportunity ID. Do not replace the existing rule with an easier baseline.

Count eligible, excluded, missing scores and immature outcomes separately. Compare the
same scored opportunities at the same capacity. Count progressions in the next 30 days,
hits among selected opportunities and the share of all progressions found. Withhold the
share if none progressed. An unknown outcome remains unknown. Wait until the outcome
window closes and the source is complete before assessing a week.

Keep repeated observations together by account when estimating uncertainty. Record
exposure differences and common weekly shocks before choosing a sampling method.
Use the last complete window once. A ranking result cannot establish the effect of
outreach. The trial makes no CRM writes.

## M26a · Does the forecast improve on the frozen budget?

The [sample ledger](../../tests/fixtures/budget-close.csv) has two cost centers and two
months. Amounts are integer US cents on an accrual basis. The reference budget was fixed
on December 1, 2025. Use the forecast issued before each month and the first signed close
for that month. The review cutoff is March 6, 2026 at 00:00 UTC.

Match each center, period, currency, reporting basis and close revision exactly once.
Reject a missing period, repeated key, mismatched revision or close first known after
review. The consumer owns these rules and reconciles amounts before computing losses.

| Check | Budget | Forecast |
| --- | ---: | ---: |
| Total against 50,000 cents of actual expense | 52,400 | 49,800 |
| Signed difference from actual | +2,400 | −200 |
| Mean absolute error per center and month | 600 | 250 |

A March 9 correction to January changes the source revision. Keep the original result
and require a separate review. The example uses the first day to identify each forecast
month and the close timestamp to determine when the outcome is available.

Both minimal wheel installations returned a 350-cent reduction in mean absolute error.
The two cost centers fall below the example’s ten-unit minimum, so the report blocks
a conclusion about improvement.

## M26b · Independent ledger check

On December 19, 2026 UTC, an independent AI reader wrote a separate calculation
from the specification and CSV. The expected totals were visible. Python 3.12.16
ran in isolated mode with the two
0.1.2.dev0 engine and contract wheels. Delivery was absent. From opening the protocol
to the first result took 46 seconds, including 0.141 seconds to run the script in an
existing installation. All four rows matched, with no exclusions or unexpected errors.

Subtract actual expense from each prediction. The four budget errors were +600 cents
each. In both months the forecast was 300 cents below actual in east and 200 cents
above actual in west. Mean signed error moved from +600 to −50 cents. Absolute error
fell by 350 cents with equal center weights. The lower bound was 300 cents.
Reversing the rows preserved the result. The reader rejected nine changes
covering a missing month, duplicate row, currency, basis, revision, late correction,
late forecast, changed budget date and missing actual.

A second automated check rebuilt the minimal environment from `e314f69` and used exact
fractions to check the fixture. The first build command supplied two package flags and
failed. Building one wheel per command succeeded in a 2.249-second run including
installation and comparison. Both checks found the same sample-size blocker.
This synthetic reconciliation provides no finance sign-off or independent evidence
of training history. Two centers observed in the same months may share shocks.

## M27a · What changes when one unit has more observations?

Freeze the comparison before running the [unequal-history example](../../tests/test_assessment_engine.py).
Use the entity as the independent unit. Define gain as reference absolute error minus
candidate absolute error. Ten entities have one observation each and lose 2 units each.
One entity has 100 observations and gains 1 unit on each.

The primary estimate gives each entity equal weight. It must equal −19/11. The descriptive
row average must equal +80/110. Use absolute tolerance 1e−12. Preserve paired observations.
Reject incomplete pairs and report missingness. Do not switch weighting after seeing
the result. Under the proposed alternative a positive mean entity gain favors the candidate.
The example checks arithmetic and direction only. A population claim still requires an
independent sampling design and replication. See the [sampling plan](sampling.md).

## M27b · Reproduce the unequal-history study

Check the M27a arithmetic on the original synthetic population. The primary
measure is mean gain per entity in USD. The row mean is descriptive. Preserve
the weighting, horizon, panel and all blockers even when the signs disagree.

### Frozen inputs

Use the [assessment fixture](../../tests/test_assessment_engine.py) named
`test_equal_entity_weight_can_reverse_the_sign`. For i from 0 through 109,
pair key kᵢ with entity uₘ where m is the smaller of i and 10. Group every row
under `all`. The decision and availability time is January 1, 2025 at 00:00 UTC.
The outcome time is January 2 at 00:00 UTC plus i seconds. Maturity is January
3 at 00:00 UTC. Use the entity split with training entity `previous`, a January 1
training cutoff and a January 21 review at midnight UTC. Keep the example
model, baseline and snapshot. Require at least 10 rows, 5 entities, 3 units
per required group and a gain of 0.01 USD.

Actuals are zero. On the first ten rows, candidate and reference predictions
are 2 and 0. On the other 100 they are 0 and 1. Require 110 complete pairs,
11 entities, 11 units in `all` and zero in the required group `absent`. Stop
on changed identities, reassignment, missing or extra data, duplicates or
a changed roster. Restore frozen order after checking each pair.

### Independent calculations

Subtract candidate absolute error from reference absolute error. The equal
entity estimate is (10 × −2 + 1) / 11 = −19/11. Weighting rows instead gives
(10 × −2 + 100) / 110 = +80/110. Keep both signs.

Draw 11 entities with replacement, keeping each history together. If the long
history appears k times, entity gain is (3k − 22) / 11 and row gain is
(102k − 22) / (99k + 11). The lowest possible value is −2. Its probability
is (10/11)¹¹, greater than 5%, so the exact fifth percentile is −2.
Check the seeded, finite estimates separately. Each calculation uses 1,000
draws and a one-sided 5% lower tail.

| Calculation | Entity order and random stream | Lower bound |
| --- | --- | --- |
| Assessment | Lexical entity ID order, PCG64 seed 7 | 50th smallest draw |
| Promotion | First appearance in the frozen roster, PCG64 with the study seed below | Linear interpolation between draws 50 and 51 in ascending order, capped at the point estimate |

The promotion seed is the unsigned integer represented by the first 16 hex
digits of the project digest of `{"bootstrap":{"study":"unequal-history"}}`.
Use exact fractions and multiplicities in the reference calculation. Shared
draw streams test arithmetic. They establish no coverage guarantee.

### Acceptance and refusal

Require finite estimates and bounds within absolute error 1e−12 of the
reference, zero relative tolerance and exact counts. Require 1,000 usable
promotion draws with no exclusions. Distinguish configured assessment draws
from those counted independently. Preserve both assessment blockers
`insufficient group absent` and `gain not established`.

The experimental interval must refuse the 11-cluster panel with
`insufficient clusters`, zero attempts and neither estimate. Check
`unknown` and `common_shock` separately on a 30-cluster control for
`unsupported dependence`. Keep the original panel unchanged.

Removing k0 leaves 109 submitted and matched pairs out of 110. Replacing
k0 with another k1 keeps 110 submissions but only 109 distinct matches.
Report both the missing and repeated pair. Refuse reassignment of k0 to
u10 and removal of k0 from both the plan and submissions. Never average
a shortened panel. Also reject changes to values, dates or method. Retain discrepancies and investigate against the
original design before replay. A field replication requires separate independent review.

### Reproduce the synthetic comparison

From the repository root with Python 3.12 and the locked development
environment, run the read-only check. It prints JSON to standard output.

```sh
uv run --locked python scripts/check_repeated_measures.py
uv run --locked python -m pytest -q tests/test_repeated_measures.py tests/test_assessment_engine.py tests/test_resampling.py tests/test_reference_protocols.py tests/test_roadmap.py
```

The local engineering review on December 19, 2026 UTC used the inputs above
at revision `fa86aae`. All 102 focused tests passed. All 110 pairs matched.
Equal weighting gave a reference loss of 1/11 USD and candidate loss of
20/11 USD. The gain was −19/11 USD per entity. The row gain was +80/110
USD because the longest history accounts for 100 of 110 observations.

Both lower bounds matched −2 USD within tolerance. The reference calculation
used 1,000 draws per method. Promotion reported 1,000 usable draws and zero
exclusions. Assessment specifies 1,000 draws and reports no usable count.
Its required group was empty and gain was unproven. The experimental method
refused the original sample, all three edits and both unsupported designs
before drawing. The separate roster check also rejected the shortened plan.

Require exit status zero and a complete report ending in
“Synthetic arithmetic reconciled. Population inference withheld.”
On failure discard partial output, retain the diagnostics privately, check
the frozen inputs and locked environment, and repeat the same command.
These results verify arithmetic on one fixture. The shared lower bound
cannot distinguish every change in sampling or establish population coverage.

## Run the examples

```sh
uv run --locked python -m pytest -q tests/test_reference_protocols.py tests/test_business_baseline.py tests/test_assessment_engine.py
```

The tests cover the synthetic ledger, a rejected revision, the existing one-cutoff ranking
example and unequal histories. See the [application decisions](#application-dependencies) for limits on use.

## Recheck the first signed close

From the locked enhancement checkout, run
`.venv/bin/python -m pytest -q tests/test_reference_protocols.py tests/test_fiscal_periods.py tests/test_simulated_cashflow.py`.
The first two files reconcile the four signed observations against the
[synthetic budget](../../tests/fixtures/budget-close.csv). A separate test
checks [simulated paths](simulation.md). Keep simulation results out of the
forecast accuracy comparison.

The N04 replay matched the 600-cent budget error and 250-cent forecast
error per observation. Equal weighting by center gave a 350-cent improvement.
Two centers fall short of the minimum ten and may share monthly shocks.
Withhold a recommendation. The original March 6 cutoff excludes the March 9
correction. Six further controls changed a timestamp or amount under an
unchanged revision. The frozen ledger digest refused all six. If a revision
changes, retain the original close and start a separate review.

## Replicate both weighting choices

Run `.venv/bin/python -m pytest -q tests/test_study_replay.py` from the
locked enhancement checkout. The test matches the frozen roster by key
and uses exact fractions on all 110 observations. No rows were excluded.
The candidate wins 100 rows and loses ten, with no ties. Across entities
it wins once and loses ten times, also with no ties. Equal entity weight
gives −19/11 USD. Equal row weight gives +80/110 USD.

Retain the planned entity result. The missing group and limited independent
support prevent a population conclusion. A dropped row stops the overall
calculation. A second look and a separate shared-shock control each block
inference. Investigate any discrepancy before relying on either sign.
