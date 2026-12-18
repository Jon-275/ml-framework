# Forecast tomorrow's hourly demand

Would the same hour last week predict meter demand better than the same hour yesterday? Compare both methods on the same meters and timestamps. This historical exercise runs from an ML Delivery installation without GTM Toolkit.

```sh
python -m ml_delivery.demand_pilot
```

The default uses five synthetic meters. Each of three forecast origins produces 24 hourly estimates per meter. That gives 360 comparisons across five meters. The last day of each series stays out of the calculation for a separate audit. No method uses a measurement recorded after its forecast origin.

## Read the result

- **MAE** is the mean absolute error in kW of hourly average power. It describes the size of a typical error in the meter's original unit. Energy over an interval would use kWh.
- **MASE** divides each absolute error by the average absolute change from the same hour yesterday in that origin's training window, up to 672 hours. The report averages those scaled errors separately for each meter. Lower is better on both measures.
- **Exclusions** list meters whose first training window has a zero scale. The cohort stays fixed. An all-zero cohort, a scale that later reaches zero or an incomplete calendar stops the comparison.
- **Blockers** flag exclusions and too few distinct meters. The demonstration minimum of three meters only checks coverage. It cannot establish statistical independence, significance or operational value.

The summary includes source, policy, panel and result digests. The Python function `ml_delivery.demand_pilot.run_pilot()` returns the paired observations in `rows`. Use `forecast_origin`, `target_time` and `entity` to trace each prediction. Synthetic outcomes have no bearing on live demand.

Reloading a saved result checks that its policy digest covers the declared minimum number of meters, forecast windows and comparison methods. Before using a result as evidence, call `ml_delivery.demand_pilot.verify_pilot(result)` for synthetic data or `verify_pilot(result, archive=archive_path)` for public data. This repeats the comparison from source. Check the policy digest against your own approved settings separately.

## Repeat with public measurements

Supply a local copy of [ElectricityLoadDiagrams20112014 by Artur Trindade](https://doi.org/10.24432/C58C86), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Choose a new workspace. The reader checks the archive digest and saves the preparation recipe, attribution and verified snapshot. It never downloads data.

```sh
python -m ml_delivery.demand_pilot --series 3 \
  --archive electricityloaddiagrams20112014.zip --workspace work/demand-01
```

The [electricity reader](../packages/ml_delivery/src/ml_delivery/electricity.py) selects meters using the first 28 days of 2013. It averages each group of four quarter-hour readings, preserves the original clock-change adjustments and labels each hour at its end. The UTC labels encode a regular Portuguese source clock. They do not represent a physical timezone conversion. The comparison assumes readings were available at the end of each hour. Verify publication delays separately before considering a live forecast.
