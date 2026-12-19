# Choose the close for a forecast

Use the [fiscal calendar](../../packages/ml_framework/src/ml_framework/fiscal_periods.py)
to answer two different questions. What was available when the forecast
was issued? Which signed amounts did the reviewer agree to use later?
Keep the two views separate. The application supplies the accounting
policy, the approved snapshots and the expected population.

## Fix the calendar and units

List consecutive periods in time order. Each includes its start and
excludes its end. Use unique labels and explicit boundaries, even for
a short period or an extra fiscal week. Supply timezone-aware instants
at microsecond precision or coarser. Comparisons use UTC.

Declare all series, one currency code, the reporting basis and the
number of minor units per major unit. Use signed integer amounts in
minor units. Never pool currencies or infer a conversion. Validate the
code and scale against the owner's policy. An actual zero stays in the
comparison. Withhold any ratio with a zero denominator, count it and
report the reason. A missing amount must never become zero.

## Choose periods and revisions

1. Freeze the budget by the forecast issue time. Call `forecast_targets`
   with the issue time, first target label and horizon. Issue strictly
   before the first target starts. Horizon one means that first period.
   Each further step advances one calendar position, including periods
   whose actuals have yet to arrive.
2. Build a `CloseHistory` from an independently checked extract.
   Preserve the [snapshot evidence](../source-reconciliation.md) and
   extract revision separately from each period's revision. An unknown
   legacy close revision stays unknown. Each signed version must include
   every expected series exactly once, even when only one amount changed.
3. Call `history_at` for a contiguous range of past periods. A period
   must have ended by signing. Record when the signed version first
   became available. That instant cannot precede signing. Both clocks
   must advance strictly across revisions of a period. The latest
   version available at or before the origin qualifies.
4. Freeze the forecast with its origin, series and target periods.
   Call `review_at` with a separate cutoff and one exact revision per
   requested period, in calendar order. The version must be available
   by the cutoff. A newer revision cannot replace a pinned one.

Both selectors check the whole supplied extract before returning a
complete view. A malformed later version invalidates that extract.
A valid later correction leaves earlier selected amounts unchanged.
Keep the full source digest and the selection digest with each result.
The latter binds the calendar, cutoff, policy and selected closes.
Compare against independently retained identities. A digest alone
cannot establish completeness, signing authority or when data was known.

If a version is missing or unavailable, withhold the comparison.
Check the period roster, signatures, revision history and release times
privately. Reopen the original trusted snapshot and environment for
replay. Reconcile a correction under a new source revision and a
separate review. Never edit the previous result.

## Reconcile the example by hand

From a locked development checkout run
`devloop tasks verify --task fiscal-periods`. The [checks](../../tests/test_fiscal_periods.py)
use synthetic inputs and disposable workspaces. No live ledger is needed.
The [budget example](pilots.md#m26b--independent-ledger-check) uses
[these four rows](../../tests/fixtures/budget-close.csv) in US cents
on an accrual basis, with 100 cents per dollar.

Use calendar months starting at midnight UTC on the first day.
The fixture gives one availability time per close. For this example
assume signing and availability coincide. The budget was fixed on
December 1, 2025. The December 31 and January 31 noon UTC forecasts
preceded both closes. January actuals first qualify on February 5
at noon UTC, February actuals on March 5 at noon UTC.

At midnight UTC on March 6, 2026, use `jan-v1` and `feb-v1`.

| Period | Actual cents | Budget cents | Forecast cents |
| --- | ---: | ---: | ---: |
| January | 22,000 | 23,200 | 21,900 |
| February | 28,000 | 29,200 | 27,900 |
| Total | 50,000 | 52,400 | 49,800 |

Subtract actual from prediction for each center and month. All four
budget errors are +600. Each month the east forecast error is −300 and
the west error is +200. Mean signed error is +600 for budget and −50
for forecast. Mean absolute error is 600 and 250 respectively. The
350-cent difference is descriptive. Two centers fall below the example's
ten-unit minimum for inference.

At noon UTC on March 9, add a complete `jan-v2` with east at 10,100
and west unchanged at 12,000. A separate review using `jan-v2` and
`feb-v1` now sums to 50,100. Budget and forecast mean absolute errors
become 575 and 275. The original review still sums to 50,000.

On December 19, 2026 UTC, the local engineering review at `c1a4903`
passed all 146 focused checks. Both totals and the errors matched.
A one-microsecond early request failed. Reversed inputs preserved
identity. Incomplete revisions, ambiguous times and unit changes were
refused. Unknown field names stayed out of validation messages and
structured error paths. The existing balanced-grid runner is unchanged. This exercise
confers no financial approval and tests no fiscal forecasting method.

## Compare forecasts at past issue times

Use [compare_vintages](../../packages/ml_framework/src/ml_framework/vintage_backtest.py)
on a private development extract. A vintage is the set of versions
available at one issue time. Keep any reserved evaluation data separate.
This calculation runs in memory and writes no model or release.

1. Set up the fiscal calendar and close history above. Choose consecutive
   training periods and a season length in fiscal periods. Include at
   least two seasons in the training window.
2. For each `Origin`, supply `issued_at`, the last training period
   `training_end` and `first_target`. Advance issue times and training
   ends. Keep target windows in order without overlap.
3. Put the origins in a `VintagePlan` with one `window`, `season` and
   `horizon`. Supply `revisions` as a tuple of target close versions in
   issue order, then horizon order. Set a separate review `cutoff`.
4. Compare the three predictions in each matched row with its pinned
   actual. Subtract actual from prediction for signed error. Keep the
   calendar, plan, pins, environment and approved input snapshot with
   the private result. Check each fold's training, forecast and review
   digests separately from the full source digest.

Horizon one means the first target. The forecast lead counts every
calendar step since training ended. Skip no steps for unpublished
periods. For each series, naive repeats the last training amount.
Seasonal repeats the last cycle at the target's position. Drift adds
the average change per period from the first to last training value
for each step of lead. Keep fractions of a minor unit without rounding.
The scale is the mean absolute change over one season in training.
Count rows with zero scale in `zero_scale_rows`. Keep their raw errors
and withhold any division by that scale.

### Check the synthetic comparison

From the locked checkout, run the [worked example](../../tests/test_vintage_backtest.py).

```sh
uv run --locked python -m pytest -q tests/test_vintage_backtest.py
```

The calendar starts January 1, 2025 UTC and repeats four, four and
five weeks. Each close becomes available one day after period end.
Use four training periods, a two-period season and two targets per
issue. Issue one day before P6, P8 and P10. The first issue uses
P1 through P4. P5 has yet to close, so P6 and P7 have leads two and
three. Series A starts at 10, 20, 16 and 28 cents. Its drift is six
cents per step. The seasonal scale is (6 + 8) / 2 = 7 cents.

| Target | Actual | Naive | Seasonal | Drift | Drift error |
| --- | ---: | ---: | ---: | ---: | ---: |
| P6 | 38 | 28 | 28 | 40 | +2 |
| P7 | 50 | 28 | 16 | 46 | −4 |

Across both series, expect 12 matched rows, 36 predictions and no
missing pairs. Two first-issue rows for series B have zero scale.
A P6 correction known exactly at issue two changes that fit. One
microsecond later it first enters issue three. Neither changes issue
one. A revised P11 review changes the selected actual and leaves all
forecasts intact.

If any required close, pin or prediction fails, withhold the whole
comparison. Check the private source and cutoffs. Replay the original
before running a correction separately. Keep the regular-grid runner
for its existing models and receipts. These fiscal comparisons are
descriptive. They provide no interval, promotion decision or financial
approval. See the [limits on inference](inference.md).

## Check errors and interval coverage

Use [report_horizons](../../packages/ml_framework/src/ml_framework/forecast_horizons.py)
to check how often a signed close fell inside a specified band. Use
the same private development inputs as `compare_vintages`. The report
rebuilds the comparisons in memory. It writes no files.

Before seeing outcomes, save one symmetric half-width per horizon
in integer minor units. Use the same bands for all methods. Pass the
tuple as `half_widths`. A width of zero tests for an exact match.
Use `None` to mask an unsupported horizon. A missing slot or pin
invalidates the report. Correct the original inputs privately and
rerun. Retain the width policy with the calendar, pins and snapshot.
The band digest binds the widths to each issue's forecasts. It cannot
establish when the policy was chosen.

Read `periods` in issue and horizon order. Read `horizons` from
horizon one. Each summary counts all matched rows, unsupported rows
and rows with zero seasonal scale. A flat history may also be
unsupported. Never add these two counts together. A zero scale
precludes division by scale and has no effect on fixed-width bands.

A masked period or horizon has no metrics. Its rows count toward
`matched` and `unsupported` with the reason “no band declared”.
The `total` estimates use supported rows only. When none qualify,
the total also has no metrics. Review all raw point predictions
separately with `compare_vintages`.

For each method, count one observation per supported series and
target. Add prediction minus actual for signed error. Add individual
absolute errors before they can cancel. Divide each sum by the
supported count to get bias and mean absolute error (MAE). Count
an actual on either endpoint as a hit. Coverage is hits divided by
the same count. Add period sums and counts before calculating rates.

### Reproduce the report

Use the two-series ledger above. For this arithmetic exercise only,
set `half_widths=(5, 10)` cents. The [independent ledger check](../../tests/test_forecast_horizons.py)
uses literal forecasts and tests both endpoints.

```sh
uv run --locked python -m pytest -q tests/test_forecast_horizons.py
```

| Method | Actual cents | Predicted cents | Signed error | Sum of absolute errors | Hits / supported |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive | 335 | 220 | −115 | 151 | 4 / 12 |
| Seasonal | 335 | 190 | −145 | 181 | 3 / 12 |
| Drift | 335 | 320 | −15 | 277/3 | 7 / 12 |

Drift has bias −5/4 cent and MAE 277/36 cents. At horizon one,
P6, P8 and P10 contribute +9, −10 and +6 cents of signed error.
Their absolute error sums are 9, 40/3 and 6. Four of six actuals
fall within five cents. At horizon two, three of six fall within
ten cents. With `(5, None)`, six rows are unsupported and pooled
drift coverage becomes 4/6. With `(None, None)`, all 12 are masked.

These are descriptive checks of fixed bands on repeated observations.
They establish no nominal coverage, calibration or method superiority.
The [paired cluster interval](sampling.md#check-a-paired-cluster-interval)
addresses a different question about independent clusters.

On December 19, 2026 UTC, the local engineering review at `5e13339`
passed 162 focused checks. The three totals, both masks and all
six periods matched. A later P11 review changed the drift error
sum to −50 cents and preserved the bands. A failed calculation
withheld the report. Replaying the original inputs reproduced it.
Run `devloop tasks verify --task forecast-horizons` for the full check.
