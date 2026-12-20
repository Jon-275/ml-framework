# Multiple-series forecasting walkthrough

The forecasting demo runs locally on macOS with Python 3.12. The forecasting task has its own small `Forecaster` interface; model contracts compose datasets, task settings and interchangeable algorithm adapters. Delivery, snapshots, artifact storage and the run journal remain shared with classification.

## Algorithms and evaluation

Supported choices are `naive`, `seasonal-naive`, `autoets`, `autoarima` and `mlforecast-random-forest`, the forecasting ids of the [algorithm catalog](../packages/ml_framework/src/ml_framework/algorithm_catalog.py); contracts record that id, and so do the saved `models/electricity` contracts. The older dotted ids (`statsforecast.autoets`, `mlforecast.random-forest`) still load and run, but are deprecated: the run result's `warnings` names the catalog id to write instead, and the contract digest differs from the same contract under the catalog id. `prophet` is not run by `ml-delivery`; it runs only from Python, through the model registry. None is tuned: the catalog says why for each. The latter fits one pooled random forest across series using lags 1, 24 and 168 plus hour/day-of-week features. AutoARIMA uses a capped stepwise approximate search, one worker and 12 candidate fits by default. AutoETS/AutoARIMA and the baseline use the first configured seasonal period (24 here); the second declared period does not automatically create a multi-seasonal statistical model. Search limits and lag definitions are versioned model parameters.

Every origin fits fresh models on at most 672 hours. Origins are nonoverlapping, candidates and baselines use identical grids, and final audit hours remain excluded. Earlier validation observations may become history at a later origin. MASE uses each origin's training-only seasonal-difference scale; the aggregate is the mean of per-series MASE across all origins. A zero initial scale excludes a series before seeing its validation targets; a later zero scale on an included series fails the run. Gaps, unbalanced calendars, nonfinite targets and incomplete predictions are rejected.

Each result names the forecaster that ran by its catalog id in `algorithm_id`. Results record origins, training counts, per-series scales/scores, excluded series, prediction digests, snapshot identities and fitted-artifact digests. Library fit warnings appear in `fit_warnings`; search-submodel convergence warnings do not prove that the selected fit failed or converged. Two upstream Pandas deprecation warnings can appear during MLForecast prediction. External future covariates are currently rejected; calendar features are derived from timestamps.

## Synthetic quick start

From the project folder:

```sh
uv sync --locked
uv run --locked ml-delivery --workspace work/my-forecast forecast-demo --series 3 --periods 1008 --horizon 24 --run-prefix day-ahead
uv run --locked ml-delivery --workspace work/my-forecast forecast-demo --series 3 --periods 1008 --horizon 168 --run-prefix week-ahead
uv run --locked ml-delivery --workspace work/my-forecast status --run-id day-ahead-autoets
```

`forecast-demo` saves each contract it builds as `WORKSPACE/contracts/PREFIX-ALGORITHM.model.json`, and the policy as `WORKSPACE/contracts/electricity-forecast-accuracy-v1.policy.json`, so you can run one with `forecast-run`. The policy is sized to the demo's own panel: it scores series x windows x horizon rows (216 at the defaults), the promotion test needs at least 100 events, and the minimum gain is 0.05 MASE, about one bootstrap standard error there. At the defaults AutoARIMA (MASE 0.6807, gain 0.3162, lower bound 0.2199) and the pooled random forest (0.3237, gain 0.6731, bound 0.6486) are `eligible` against seasonal naive (0.9969); AutoETS (0.9984) retains. A smaller panel, such as 2 series x 2 windows x 24 hours = 96 rows, is refused with `FORECAST_DEMO_TOO_SMALL` before anything is saved. To retry the refused example, use the three series and three windows above.

Both runs have just three independent series. Increasing the horizon raises
the scored rows from 216 to 1,512 and the reserved rows from 72 to 504.
It adds no series. Before using a recommendation, [check independent support](roadmap/sampling.md#withhold-a-recommendation-on-sparse-evidence)
and read `fit_warnings` for each model. The synthetic demo keeps its original
decision rule.

To replay the day-ahead model, match the audit period to its 24-hour horizon.

```sh
uv run --locked ml-delivery --workspace work/my-forecast forecast-run --snapshot synthetic-panel-v1-3-1008-7-db --model work/my-forecast/contracts/day-ahead-autoets.model.json --policy work/my-forecast/contracts/electricity-forecast-accuracy-v1.policy.json --run-id day-ahead-autoets --audit-steps 24
```

That replays the recorded run; change the contract and use a new run ID to try a variation. Use `--source csv` to replay the equivalent file snapshot. Reusing an unchanged run ID returns verified saved results. Changed code/dependency/configuration/data bindings require a new ID; corrupted artifacts or saved rows fail verification. The small Python example is `examples/forecast_demo.py`.

## Score a frozen release

For an authorized release, supply a complete regular snapshot with the original
series roster, including any excluded for zero initial scale. The forecast uses
the most recent eligible frozen fit. Later loads do not update it. Output covers
only the original evaluated series, once per requested future step. A changed
roster needs a new evaluation. Correct an invalid roster or off-grid origin before
retrying the batch. Preserve prior receipts and quarantine historical batches
whose series or timestamps cannot be reconciled to their inputs.
