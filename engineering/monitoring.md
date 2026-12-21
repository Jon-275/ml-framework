# Check whether scores and outcomes have changed

Run this example with ML Delivery installed. Use complete scoring windows from one classifier with the same population definition, positive outcome and horizon. Supply a unique observation key and scoring instant for each prediction. Reuse that pair exactly when the outcome arrives.

```python
from datetime import UTC, datetime, timedelta

from ml_delivery.monitoring import Observation, Outcome, monitor

start = datetime(2026, 1, 1, tzinfo=UTC)
day = timedelta(days=1)


def observation(offset: int, score: float) -> Observation:
    """Build one synthetic prediction with a two-day outcome window."""
    time = start + offset * day
    return Observation(key="a", scored_at=time, mature_at=time + 2 * day, score=score)


result = monitor(
    (observation(0, 0.1),),
    (observation(3, 0.1), observation(4, 0.8)),
    (Outcome(key="a", scored_at=start + 3 * day, recorded_at=start + 5 * day, actual=0),),
    as_of=start + 5 * day,
)
assert result.total_variation == 0.5
assert (result.matched, result.missing, result.immature) == (1, 0, 1)
print(result.model_dump_json(indent=2))
```

The reference window must precede the current window. Five equal bands include the lower edge and exclude the upper edge, except the last band includes 1. Total variation is half the sum of absolute differences in the bands’ shares across windows. Zero means equal shares and one means no overlap. This measure can miss movement within bands.

For each current score, wait until its outcome window closes even if a label arrives early. A closed window with no label available by the cutoff counts as missing. Recompute with a later cutoff to include late outcomes. Unmatched or duplicate label keys stop the comparison.

Compare mean score with observed positive rate in each band. The Brier score averages squared prediction errors over all matched, mature rows. Empty estimates are null. Interpret these as calibration diagnostics only for scores intended as probabilities. Repeated accounts receive one vote per observation. Missing outcomes and sparse bands can distort comparisons.

Check the model, timestamps, completeness and source data independently. Keep even aggregate reports private where small counts could identify individuals. This historical summary sets no thresholds and authorizes no release or customer action.

## Review one scoring window

The development engine includes [the monitoring calculations](../packages/ml_framework/src/ml_framework/monitoring.py).
Existing delivery imports remain available. With the development wheels for
`ml-framework` and `ml-contracts` installed,
use `summarize` when no earlier score distribution is needed.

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

Expect `1 0.64 1.0`. The score of 0.2 belongs in the second band. Its squared
error is (0.2 − 1)². A single outcome cannot establish calibration. If the join
fails, check the full scoring instant and key on both sides. Preserve earlier
results when reviewing a later cutoff.

## Check calibration on later outcomes

Compare a fixed binary classifier with a version that adjusts its probabilities.
[Calibration](../packages/ml_framework/src/ml_framework/calibration.py) fits an
increasing isotonic curve on a separate window. Higher scores can share a
probability. The fit can combine almost equal scores. If only one distinct
score remains, preparation stops. Scores outside the fitted range receive
the nearest endpoint.
Check `review.support` for that range, the number clipped and both windows’ class counts.

Before looking at final outcomes, freeze the model, full feature table, scoring
times and outcome windows. Use the temporal split. Supply a separate, complete
set of labels for fitting and another for calibration. Each label must have
matured and been recorded by its stage cutoff, before the next window starts.
Declare any keys used to choose features or tune the model in `selection_keys`.
Only retained fit keys qualify.

Run this synthetic example after `uv sync --locked` with the project Python,
or install the development ML Delivery wheel and its dependencies. The engine
needs `ml-framework[tabular]`. Delivery provides the sample data. The example
keeps predictions in memory and leaves saved models and receipts unchanged.

```python
from datetime import timedelta
from ml_contracts import SplitSpec
from ml_delivery.demo import demo_model, synthetic_dataset
from ml_framework.calibration import CalibrationPlan, evaluate_calibration, prepare_calibration
from ml_framework.data import keys
from ml_framework.monitoring import Outcome, WindowMember

spec, table = synthetic_dataset(50)
model = demo_model(spec.model_copy(update={"split": SplitSpec(strategy="temporal")}))
features = table.drop(columns=["renewed"])
members = tuple(
    WindowMember(key=k, scored_at=t, mature_at=t + timedelta(seconds=30))
    for k, t in zip(keys(features, spec), features.observed_at, strict=True)
)
plan = CalibrationPlan(
    model_digest=model.digest(),
    members=members,
    selection_keys=(),
    fit_at=members[29].mature_at,
    calibrated_at=members[39].mature_at,
)


def outcomes(start: int, stop: int) -> tuple[Outcome, ...]:
    """Read only the requested synthetic outcomes."""
    return tuple(
        Outcome(
            key=m.key,
            scored_at=m.scored_at,
            recorded_at=m.mature_at,
            actual=int(table.renewed.iloc[i]),
        )
        for i, m in enumerate(members[start:stop], start)
    )


prepared = prepare_calibration(
    model, features, plan, fit_outcomes=outcomes(0, 30), calibration_outcomes=outcomes(30, 40)
)
review = evaluate_calibration(prepared, outcomes(40, 50), as_of=members[-1].mature_at)
for window in (review.raw, review.calibrated):
    print(window.matched, round(window.brier, 4), [b.observed_rate for b in window.bands])
```

The first 30 observations fit the classifier, the next 10 calibrate it and the
last 10 measure performance. With the locked environment, Brier loss rises from
0.1464 to 0.1523. Lower is better. The calibrated first band has a positive rate
of 0.25. A band without matches prints `None`. Ten outcomes cannot establish
whether the adjustment helps. Check the [worked tests](../tests/test_calibration.py)
for ties, missing labels and a hand calculation.

For other tables, use `ml_framework.data.normalize` with `scoring_spec(model.dataset)`
on the target-free input before deriving `keys`. Use `split_dataset` with that
same schema to identify the train, validation and test rows. These correspond
to fit, calibration and final review. The label horizon removes the last
`max(label_horizon - 1, 0)` distinct periods before each boundary. Keep those
rows in the plan and feature table, omit their labels and check `support.purged`.

If preparation fails, preserve the refusal. Check the key and time pairs,
cutoffs, complete labels, both classes in each development window and variation
in the calibration scores. Never fill gaps from the final window. For late final
outcomes, rerun only `evaluate_calibration` on the same private `prepared` object.
Each observation counts once, even for repeat entities. Verify feature timing,
identity aliases, prior selection and roster completeness independently.
The engine cannot detect undisclosed use or seal a final read. A changed design
requires fresh final observations. This review cannot authorize deployment.

## Decide when a shift needs review

Use the [30-day example policy](../examples/drift_policy.py) for a private
offline rehearsal. The thresholds below are fixed for the exercise.
A consumer must set its own operating limits before using alerts.

1. Supply a complete reference and later current roster for the same
   model, population, positive event and 30-day horizon. Preserve both
   rosters, input revision, evaluation time and policy version. Count
   observations, including repeated entities. No independence is assumed.
2. Compare the five score bands above. Require 100 observations in each
   window. Below that floor, report `insufficient`. Otherwise, total
   variation of at least 0.10 means `review`. Smaller shifts report
   `below`. Compare exact counts before rounding. Outcome availability
   has no effect on this score check.
3. Match every current outcome by key and UTC scoring instant. Append
   corrections under new recording times. Stop on orphaned keys, duplicate
   instants or records dated at or before scoring. Validate the supplied
   history, then use the latest revision available by the cutoff. Recompute
   under a new cutoff and keep the earlier report.
4. Count a window as immature until exactly 30 days after scoring. After
   that, distinguish no visible record (`missing`) from a visible withdrawal
   (`unknown`). Either raises `gap_review`. Resolve gaps with the data
   steward. A recorded zero is a non-event. It is a true negative only
   when the score was below 0.5.
5. Reconcile immature, missing, unknown, zero and one counts to the
   current roster. For closed windows, `first_late` counts records first
   reported after maturity and `corrected` counts identities with multiple
   visible revisions. These two diagnostics can overlap. Show Brier loss
   only with 100 or more current scores and complete binary outcomes.

Keep even aggregate results private. A shift calls for checking the source
and model inputs. This example sends no messages, changes no workspace and
cannot authorize a retrain or promotion.

Repeat with `devloop tasks verify --task drift-policy` in a synced checkout.
The automated [policy checks](../tests/test_drift_policy.py) at `28ed64f`
on December 19, 2026 UTC moved 9, 10 and 11 of 100 scores into a new
band. The last two triggered review. With 99 observations, the check
withheld the decision. With 20 of 200 current scores moved against 100
reference scores, the policy again identified exactly 0.10. The tests
also replayed a delayed zero, a correction to one and a withdrawal in
every input order. Earlier reports stayed unchanged. These are synthetic
boundaries for M21a. M21b covers stored alerts and shadow replay.

## Rehearse a retraining decision

Run `uv run --locked python -m examples.shadow_retraining` in a synced
checkout. The command uses an in-memory database. It cannot contact a
provider, change an active model or authorize deployment.

On December 19, 2026 UTC the [synthetic replay](../examples/shadow_retraining.py)
at `05d10c8` recorded nine reports. Each comparison used 100 reference
and 100 current scores. The exercise supplied an independent incident
history so the reviewer could identify both kinds of error.

- Moving nine scores missed an incident. Moving ten raised a false
  alarm that the simulated reviewer dismissed.
- Moving twelve raised one alert. Reviewing the same scores a day later
  added no alert. A scripted reviewer confirmed the incident. Repeating approval
  left one request. Cancellation emptied the queue. Restoration recorded
  the simulated incumbent and kept the canceled request for review.
- One label was missing at day 30. The next four days brought a late
  zero, a correction to one, a withdrawal and a new zero. Only the two
  gaps required a data check. Earlier reports stayed unchanged.

Repeat `devloop tasks verify --task shadow-retraining` for the
[private store checks](../tests/test_shadow_retraining.py), including
competing decisions, interrupted writes and refusal of altered records.
Preserve a failed copy and replay from trusted inputs. These M21b and
M21c results establish no real alert accuracy or retraining authority.
