# Resolve a model name before replay

Use the original algorithm name **and task** to identify the estimator.
The [catalog](../packages/ml_framework/src/ml_framework/algorithm_catalog.py)
resolves each name for a given task. The table lists built-in estimators.
Check third-party registrations in the process that loads them.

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
A classification request with that alias must fail. The shorter
`random_forest` works for both tasks. If a name spans tasks, omitting the
task chooses the first matching row. Always pass the saved task for replay.
Preserve the original spelling in saved contracts. Rewriting it can
change the contract digest even when it selects the same class.

## Built-in names and dependencies

Read each row as one canonical ID and task. The estimator column is a Python
module and class. The distribution column names the package the catalog checks
for a version. The extra column gives the installation group declared in
[package metadata](../packages/ml_framework/pyproject.toml).
The base installation needs no extra. XGBoost uses `xgboost` on macOS and
`xgboost-cpu` elsewhere in this project.

| ID | Task | Aliases | Estimator | Distribution | Extra |
| --- | --- | --- | --- | --- | --- |
| `random-forest` | classification | `random_forest`, `sklearn.random-forest` | sklearn.ensemble:RandomForestClassifier | scikit-learn | tabular |
| `random-forest` | regression | `random_forest`, `sklearn.random-forest-regressor`, `random-forest-regressor` | sklearn.ensemble:RandomForestRegressor | scikit-learn | tabular |
| `logistic-regression` | classification | `logistic_regression`, `sklearn.logistic-regression` | sklearn.linear_model:LogisticRegression | scikit-learn | tabular |
| `gradient-boosting` | regression | `gradient_boosting` | sklearn.ensemble:GradientBoostingRegressor | scikit-learn | tabular |
| `ridge` | regression | `sklearn.ridge` | sklearn.linear_model:Ridge | scikit-learn | tabular |
| `linear-regression` | regression | `linear`, `linear_regression` | sklearn.linear_model:LinearRegression | scikit-learn | tabular |
| `xgboost` | classification | `xgboost.xgb-classifier` | xgboost:XGBClassifier | xgboost, xgboost-cpu | tabular |
| `xgboost` | regression | `xgboost.xgb-regressor` | xgboost:XGBRegressor | xgboost, xgboost-cpu | tabular |
| `kmeans` | clustering | `sklearn.kmeans` | sklearn.cluster:KMeans | scikit-learn | tabular |
| `minibatch-kmeans` | clustering | `minibatch_kmeans`, `sklearn.minibatch-kmeans` | sklearn.cluster:MiniBatchKMeans | scikit-learn | tabular |
| `naive` | forecasting | `native.naive` | ml_framework.forecast_models:SeasonalForecaster | ml-framework | base |
| `seasonal-naive` | forecasting | `native.seasonal-naive` | ml_framework.forecast_models:SeasonalForecaster | ml-framework | base |
| `autoets` | forecasting | `statsforecast.autoets` | statsforecast.models:AutoETS | statsforecast | forecast |
| `autoarima` | forecasting | `statsforecast.autoarima` | statsforecast.models:AutoARIMA | statsforecast | forecast |
| `mlforecast-random-forest` | forecasting | `mlforecast.random-forest` | mlforecast:MLForecast | mlforecast | forecast |

## Choose the input and construction route

- **Tabular tasks** use `model_registry.make_model(spec, dataset)` with a
  dataset contract. The [preprocessor](../packages/ml_framework/src/ml_framework/preprocessing.py)
  scales numeric features and encodes string and categorical features.
  Classification needs binary labels and both `predict` and `predict_proba`.
  Regression needs a complete numeric target and `predict`. Clustering uses
  features without a target and requires `cluster`.
- **Forecasts** use [make_forecaster](../packages/ml_framework/src/ml_framework/forecast_models.py)
  with an algorithm spec and a forecast spec. Require `forecast`, regular
  ordered history by series (`unique_id`, `ds`, `y`) and no external future
  features. Naive repeats the last observation. Seasonal naive needs a full
  season per series. The pooled forest uses scikit-learn through MLForecast
  and needs at least two observations beyond the largest lag per series.

## Historical providers

LightGBM, CatBoost and Prophet identifiers and dotted aliases still identify
saved records. Use `canonical_id(name, task)` for that lookup. The runtime
refuses to build these estimators even when another application installed
their libraries. Preserve the records and the original isolated environment.
Compare a new model on the same holdout before any deployment decision.
See [dependency advisories](../SECURITY.md#dependency-advisories).

## Check reproducibility

Pin the data revision, feature order, splits, contract, code, library versions,
parameters and runtime. Record the actual seeds and thread settings. The
tabular forest and boosting defaults use seed 42, but contract parameters
can override defaults. Forecasts also depend on the exact history, horizon
and frequency. A matching name or library version alone cannot establish
identical predictions or authorize artifact reuse.

Check all names and tasks with
`uv run --locked python -m pytest -q tests/test_estimator_inventory.py`.
If a lookup fails, check the task, package extra and spelling before loading a model.

[Engineering guide](README.md)
