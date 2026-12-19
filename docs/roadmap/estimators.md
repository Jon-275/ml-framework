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

## Inspect installed estimator providers

Use the same Python 3.12 environment as above. This read-only check lists
declarations from unpacked installations on the Python search path.
It leaves target classes unloaded and preserves the catalog and delivery
choices. Use a directory-based environment without archive imports or
custom finders. A repeated path can produce duplicate declarations.

```sh
uv run --locked python - <<'PY'
from ml_framework.estimator_providers import inspect_providers

offers = inspect_providers()
print(len(offers), "declarations")
for offer in offers:
    print(offer.provider, offer.reason or "available for review")
PY
```

An empty environment for this entry point group prints `0 declarations`.
Unreadable entry point files and special files stop discovery. Each invalid declaration has a reason.
A duplicate ID and task blocks both entries, even if one target is invalid.
Conflicting owners of an ID block all its tasks. Other IDs remain available.

### Register a reviewed class

Only use a [reviewed, isolated environment](trust.md). Registration imports
code and adds the estimator class to the process's artifact allowlist.
Inspecting metadata cannot authenticate a wheel or its dependencies.
Keep the installed environment fixed while the process runs.

The wheel declares a class under `ml_framework.estimators`. For example,
a hypothetical distribution named `example-models` could include this
entry in its package metadata.

```toml
[project.entry-points."ml_framework.estimators"]
"regression.local-ridge" = "example_models:Ridge"
```

The name combines a tabular task and a lowercase, hyphenated ID starting
with a letter. Use a direct `module:Class` target. Forecasts, factory
callbacks, aliases and entry point extras fall outside this interface.
Keep the selection in reviewed startup code, independent of discovery.
For that example, the reviewed declaration for version 1.0 would be

```python
from ml_framework.estimator_providers import Provider, register_provider

approved = Provider("local-ridge", "regression", "example-models", "1.0", "example_models:Ridge")
register_provider(approved)
```

Use an unpacked wheel with a complete `RECORD` and ordinary files under
one installation root. Include SHA-256 hashes and sizes for all payload
files. Keep the target package and defining class in that wheel.
Links, namespace packages and paths outside the root are unsupported.

Register once before starting workers. Registration rereads the entries,
checks the normalized distribution name, version, target and task, and
requires version metadata for scikit-learn, joblib and threadpoolctl. Construction still
uses the [existing model registry](../../packages/ml_framework/src/ml_framework/model_registry.py).
Use `unregister_algorithm("local-ridge")` from that registry to remove the
example registration. Removal cannot undo code executed during import.

- **Conflict** — Check the task, spelling, built-in aliases and previous
  registrations. Remove the conflict in the isolated environment.
- **Changed or missing package** — Restore the reviewed wheel versions
  and tabular dependencies. Never substitute another provider silently.
- **Discovery or registration failure** — Withhold the model, restore
  the prior environment, restart and inspect again. Treat class import
  errors as potentially sensitive.

### Verify the provider checks

```sh
uv run --locked python -m pytest -q tests/test_estimator_providers.py tests/test_estimator_inventory.py tests/test_training_transforms.py tests/test_forecasting_catalog.py tests/test_consumer_interfaces.py tests/test_roadmap.py
```

On December 19, 2026 UTC, the local engineering review passed all 108 tests
at `97749c6`. Synthetic conflicts in both orders failed before provider
import. The healthy peer registered and constructed a regression estimator.
An unreadable competing declaration and missing dependency versions
prevented registration. Failed imports and interrupted publication left
no new registration. The locked checkout reported
zero declarations. These checks cover discovery and registration. M13c
covers independent wheel installation, prediction parity and model reuse.

### Decide when to start a new run

Registration verifies the installed payload against the declaring
wheel's inventory. The registered fingerprint binds the class to sorted
relative paths and actual file contents, including sibling modules and
data. It excludes the wheel's `.dist-info` directory and `__pycache__`.
Discovery alone does not perform these checks. On a registration failure,
restore the reviewed installation and restart. Check the inventory,
file access and import paths before retrying.

Keep dependencies pinned. Use clean installations and prevent other
modules from shadowing packaged code. This check assumes a complete,
trusted inventory. It cannot detect arbitrary unlisted files, external
state, stale bytecode or changes in a running process. Direct registry
calls retain their previous fingerprint rules.

Framework source and all registered providers contribute to runtime
identity. Even a change unrelated to your model can block reuse.
Preserve the receipt and its environment. Restore the original trusted
environment for historical replay, or qualify changes under a new ID.

## Qualify an installed estimator

Use this [local wheel exercise](../../tests/test_estimator_wheel.py) to
check which changes require a new run ID. From a synced Python 3.12
checkout, run the focused tests with uv. They build the [test estimator](../../tests/fixtures/estimator_wheel/trial_estimator.py)
from local source and install it offline in temporary virtual environments.
They share the checkout's locked dependencies and framework source. They
write synthetic snapshots, run records, artifacts and predictions only in
the test workspace. No model is activated.

```sh
uv run --locked python -m pytest -q tests/test_estimator_wheel.py tests/test_estimator_providers.py tests/test_estimator_inventory.py tests/test_tabular.py tests/test_roadmap.py
```

### Expected predictions

For each integer key i from 0 to 79, the feature is i and the target is
100 + i. Train on the first 48 rows, validate on the next 16 and reserve
the last 16. The training target mean is 123.5. The standardized feature
is (i − 23.5) / √((48² − 1) / 12). Add that feature and the shift below
to the training mean. Check every key and prediction within absolute error
1e−12. Compare the mean absolute error on keys 48 through 63 against
the same calculation. Scoring all rows checks readback only.

| Check | Change from the original | Shift | Expected result |
| --- | --- | --- | --- |
| Original | Version 1.0 with offset 5 | 5 | Fit once and save 80 rows |
| Reinstall | Rebuild the same source in a fresh environment | 5 | Reuse the receipt with one attempt |
| Configuration | Set offset to 9 | 9 | Refuse the original ID and fit under a new ID |
| Implementation | Add 2 inside the prediction method, keeping version 1.0 | 7 | Refuse the original ID and fit under a new ID |
| Module setting | Add 1 outside the class | 6 | Refuse the original ID and fit under a new ID |
| Sibling module | Add 3 in a separate installed file | 8 | Refuse the original ID and fit under a new ID |
| Incompatible version | Install 2.0 | Withheld | Reject the old selection, refuse replay and fail a fresh attempt without rows |

Replacing the configuration run's rows with the original 80 rows must
also fail readback. The test restores its disposable rows before retrying. If any
check disagrees, retain the failed evidence privately, restore the
reviewed environment and repeat the exercise in a fresh workspace.
Use a new ID when inputs change. Load only artifacts from a trusted
source under a compatible runtime. A matching digest cannot establish
who built a wheel or make serialized models safe.

### M13c verification

On December 19, 2026 UTC, the first 78 local checks at `6821f14` passed
for a change inside the prediction method. A separate review changed
a module setting without changing the method. The old receipt was
reused even though all 80 new predictions differed.

After the repair at `9abe281`, local engineering review passed all 87
focused checks. Each case above matched its expected result. Across
five successful fits, only the configuration change altered the model
digest. The three code changes each altered the registered fingerprint
and runtime digest. All used the same validation panel. The original
receipt replayed with one attempt after the stale rows and version
challenges. Both saved bike spellings, `sklearn.ridge` and
`sklearn.random-forest-regressor`, produced the same predictions as their
canonical names on this synthetic panel. Their contract digests remained
distinct. This qualifies the tested wheel and aliases in this environment.
