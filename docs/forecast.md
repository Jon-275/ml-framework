# Forecast electricity demand

How well would a model have predicted demand over the next day or week?
A rolling backtest repeats that prediction at several historical cutoffs.
It fits each model using only the readings available at that cutoff.

## Run both horizons

Use the [source setup](install.md#run-the-examples-from-source) and a fresh
`work/my-forecast` directory. The demo generates 1,008 hourly readings for
each of three synthetic meters. It fits a seasonal baseline, exponential
smoothing, an automatic ARIMA model and a pooled random forest.

```sh
uv sync --locked
uv run --locked ml-delivery --workspace work/my-forecast forecast-demo --series 3 --periods 1008 --horizon 24 --run-prefix day-ahead
uv run --locked ml-delivery --workspace work/my-forecast forecast-demo --series 3 --periods 1008 --horizon 168 --run-prefix week-ahead
uv run --locked ml-delivery --workspace work/my-forecast status --run-id day-ahead-autoets
```

The last command checks one run. Inspect each model’s `algorithm_id`,
`decision`, `fit_warnings` and excluded series in the full output.
A completed fit can still have warnings. Investigate them before relying
on the ranking.

## Count the observations

Each of three backtest windows starts after its training data. A fit uses
up to 672 hours. Windows do not overlap. Observations from a completed
window can become history for a later fit. The final horizon stays
reserved for audit.

| Horizon | Scored meter-hours | Reserved meter-hours | Meters |
| --- | ---: | ---: | ---: |
| 24 hours | 3 × 3 × 24 = 216 | 3 × 24 = 72 | 3 |
| 168 hours | 3 × 3 × 168 = 1,512 | 3 × 168 = 504 | 3 |

Both horizons have just **three meters**. More hours improve time coverage
without adding independent meters. Common weather can make even these
meters move together. The demo requires 100 scored events. Two meters,
two windows and 24 hours give only 96, so that request fails with
`FORECAST_DEMO_TOO_SMALL`.

## Interpret scaled error

Mean absolute scaled error (MASE) makes meters with different demand
levels easier to compare. For a training window with $T$ hourly readings,
the scale $s$ is the mean absolute change from the same hour one day earlier.

$$
s=\frac{1}{T-24}\sum_{t=25}^{T}|y_t-y_{t-24}|
$$

Divide each forecast’s absolute error by the corresponding training
scale. Average the scaled errors within each meter, then give each meter
equal weight. If typical daily variation is 4 kW, a 2 kW error contributes
$2/4=0.5$. Smaller values are better.

A zero scale at the first cutoff excludes that meter. If none remain,
the run stops. A later zero scale also stops the run so the comparison
keeps the same meters.

## Compare with the seasonal baseline

The baseline repeats the daily pattern. Its measured validation MASE is
the reference for this comparison. Use that value even when it differs
from 1.

| Day-ahead method | MASE | Decision |
| --- | ---: | --- |
| Seasonal baseline | 0.9969 | Reference |
| Exponential smoothing | 0.9984 | Retain the baseline |
| AutoARIMA | 0.6807 | Eligible for review |
| Pooled random forest | 0.3237 | Eligible for review |

For AutoARIMA the gain is $0.9969-0.6807=0.3162$. The policy compares a
lower bound on the gain with 0.05. Results describe this synthetic panel.
Check the number of independent series and error by meter before selecting
a method for a real workload.

## Verify a saved result

Replay the day-ahead exponential smoothing run with its recorded inputs
and 24 audit hours. An identical request should return the saved result.

```sh
uv run --locked ml-delivery --workspace work/my-forecast forecast-run --snapshot synthetic-panel-v1-3-1008-7-db --model work/my-forecast/contracts/day-ahead-autoets.model.json --policy work/my-forecast/contracts/electricity-forecast-accuracy-v1.policy.json --run-id day-ahead-autoets --audit-steps 24
```

If a snapshot or contract changes, use a new run ID. For a frozen
forecast, check the exact meter IDs, observation clock, exclusions and
target timestamps. Equal row counts can conceal a changed set of meters.

[Compare predictions](compare.md) · [User guide](README.md)
