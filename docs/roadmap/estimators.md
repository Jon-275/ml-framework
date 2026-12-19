# Resolve a model name before replay

Use the original algorithm name **and task** to identify the estimator.
The [catalog](../../packages/ml_framework/src/ml_framework/algorithm_catalog.py)
owns resolution. The table below records the built-in mappings for compatibility
review. Third-party registrations are process-specific and need separate checks.

For example, a saved bike model names `sklearn.random-forest-regressor`.
From the repository root with Python 3.12 after `uv sync --locked`, run this
lookup without fitting the model.

```sh
uv run --locked python - <<'PY'
from ml_framework.algorithm_catalog import resolve

entry, task = resolve("sklearn.random-forest-regressor", "regression")
print(entry.id, task, entry.estimators[task])
PY
```

Expect `random-forest regression sklearn.ensemble:RandomForestRegressor`.
A classification request with that old name must fail. The shorter
`random_forest` works for both tasks. If a name spans tasks, omitting the
task chooses the first matching row. Always pass the saved task for replay.
Preserve the original spelling in historical records. Rewriting it can
change the contract digest even when it selects the same class.

## Built-in names and dependencies

Read each row as one canonical ID and task. The estimator column is a Python
module and class. The distribution column names the package the catalog checks
for a version. The extra column gives the installation group declared in
[package metadata](../../packages/ml_framework/pyproject.toml).
The base installation needs no extra. XGBoost uses `xgboost` on macOS and
`xgboost-cpu` elsewhere in this project.

| ID | Task | Old names | Estimator | Distribution | Extra |
| --- | --- | --- | --- | --- | --- |
| `random-forest` | classification | `random_forest`, `sklearn.random-forest` | sklearn.ensemble:RandomForestClassifier | scikit-learn | tabular |
| `random-forest` | regression | `random_forest`, `sklearn.random-forest-regressor`, `random-forest-regressor` | sklearn.ensemble:RandomForestRegressor | scikit-learn | tabular |
| `logistic-regression` | classification | `logistic_regression`, `sklearn.logistic-regression` | sklearn.linear_model:LogisticRegression | scikit-learn | tabular |
| `gradient-boosting` | regression | `gradient_boosting` | sklearn.ensemble:GradientBoostingRegressor | scikit-learn | tabular |
| `ridge` | regression | `sklearn.ridge` | sklearn.linear_model:Ridge | scikit-learn | tabular |
| `linear-regression` | regression | `linear`, `linear_regression` | sklearn.linear_model:LinearRegression | scikit-learn | tabular |
| `xgboost` | classification | `xgboost.xgb-classifier` | xgboost:XGBClassifier | xgboost, xgboost-cpu | tabular |
| `xgboost` | regression | `xgboost.xgb-regressor` | xgboost:XGBRegressor | xgboost, xgboost-cpu | tabular |
| `lightgbm` | classification | `lightgbm.lgbm-classifier` | lightgbm:LGBMClassifier | lightgbm | tabular |
| `lightgbm` | regression | `lightgbm.lgbm-regressor` | lightgbm:LGBMRegressor | lightgbm | tabular |
| `catboost` | classification | `catboost.catboost-classifier` | catboost:CatBoostClassifier | catboost | tabular |
| `catboost` | regression | `catboost.catboost-regressor` | catboost:CatBoostRegressor | catboost | tabular |
| `kmeans` | clustering | `sklearn.kmeans` | sklearn.cluster:KMeans | scikit-learn | tabular |
| `minibatch-kmeans` | clustering | `minibatch_kmeans`, `sklearn.minibatch-kmeans` | sklearn.cluster:MiniBatchKMeans | scikit-learn | tabular |
| `naive` | forecasting | `native.naive` | ml_framework.forecast_models:SeasonalForecaster | ml-framework | base |
| `seasonal-naive` | forecasting | `native.seasonal-naive` | ml_framework.forecast_models:SeasonalForecaster | ml-framework | base |
| `autoets` | forecasting | `statsforecast.autoets` | statsforecast.models:AutoETS | statsforecast | forecast |
| `autoarima` | forecasting | `statsforecast.autoarima` | statsforecast.models:AutoARIMA | statsforecast | forecast |
| `mlforecast-random-forest` | forecasting | `mlforecast.random-forest` | mlforecast:MLForecast | mlforecast | forecast |
| `prophet` | forecasting | `prophet.prophet` | prophet:Prophet | prophet | forecast |

## Choose the input and construction route

- **Tabular tasks** use `model_registry.make_model(spec, dataset)` with a
  dataset contract. The [preprocessor](../../packages/ml_framework/src/ml_framework/preprocessing.py)
  scales numeric features and encodes string and categorical features.
  Classification needs binary labels and both `predict` and `predict_proba`.
  Regression needs a complete numeric target and `predict`. Clustering uses
  features without a target and requires `cluster`.
- **Forecasts except Prophet** use [make_forecaster](../../packages/ml_framework/src/ml_framework/forecast_models.py)
  with an algorithm spec and a forecast spec. Require `forecast`, regular
  ordered history by series (`unique_id`, `ds`, `y`) and no external future
  features. Naive repeats the last observation. Seasonal naive needs a full
  season per series. The pooled forest uses scikit-learn through MLForecast
  and needs at least two observations beyond the largest lag per series.
- **Prophet** uses the Python [model registry](../../packages/ml_framework/src/ml_framework/model_registry.py)
  with a forecasting algorithm spec and `None` for the dataset. The caller
  supplies the model's training frame. The delivery forecast adapter rejects
  this route.

## Check reproducibility

Pin the data revision, feature order, splits, contract, code, library versions,
parameters and runtime. Record the actual seeds and thread settings. The
tabular forest and boosting defaults use seed 42, but contract parameters
can override defaults. Forecasts also depend on the exact history, horizon
and frequency. A matching name or library version alone cannot establish
identical predictions or authorize artifact reuse.

Run the [inventory checks](../../tests/test_estimator_inventory.py) in the
locked development environment.

```sh
uv run --locked python -m pytest -q tests/test_estimator_inventory.py tests/test_forecasting_catalog.py tests/test_factory_plugin_runs.py
```

If a lookup or version check fails, stop before construction. Compare the
saved task, spelling and recorded distribution version with the original
environment. Restore that environment for replay or qualify a new contract
separately. Leave receipts and drafts unchanged.

### M13a verification

On December 19, 2026 UTC, the local engineering review ran the lookup
and focused checks above. All 50 tests passed. The inventory matched
16 built-in IDs, 20 ID and task pairs and 25 distinct old spellings.
The checks tried all four tasks for each spelling and each ID.

All 15 JSON algorithm records in `models`, `examples/contracts` and
`tests/fixtures` resolved. The 12 model records and the archived release
matched the installed implementation versions. Two examples resolved by
name and failed the version check as expected.

- [Electricity model](../../examples/contracts/electricity-model.json)
  records `unresolved` for AutoETS. The installed StatsForecast was 2.0.1.
- [Forecast schedule](../../examples/contracts/forecast-schedule.json)
  records 0.1.0 for seasonal naive. The installed framework was 0.2.0.dev0.

Both examples remain unchanged. This inventory checks resolution and
version compatibility. It makes no prediction parity or plugin approval
claim.
