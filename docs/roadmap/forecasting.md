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
