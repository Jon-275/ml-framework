# Three reference studies

These specifications use synthetic inputs. Before a field trial, a consumer owner must
approve the population, data access and decision thresholds. Keep customer and ledger data
in the consumer’s environment.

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

## Run the examples

```sh
uv run --locked python -m pytest -q tests/test_reference_protocols.py tests/test_business_baseline.py tests/test_assessment_engine.py
```

The tests cover the synthetic ledger, a rejected revision, the existing one-cutoff ranking
example and unequal histories. Multiweek ranking and independent field trials remain open.
