# Database and file classifier demo

Run from the project root after `uv sync --locked`. This is a deterministic synthetic example, not production model-quality evidence.

```sh
uv run --locked ml-delivery --workspace work/my-demo demo --algorithm logistic-regression --run-id logistic-1
uv run --locked ml-delivery --workspace work/my-demo demo --algorithm random-forest --run-id forest-1
uv run --locked ml-delivery --workspace work/my-demo status --run-id logistic-1
uv run --locked python examples/binary_demo.py --workspace work/python-example
```

Add `--source csv` to train from the equivalent file snapshot. Both paths prepare the same logical dataset, split it identically and use the same task runner. The `demo` command explicitly regenerates the named synthetic source table and checks any existing fixture CSV; it does not touch other databases or user tables. `prepare-demo` performs only that preparation and snapshot step.

## Use explicit model configurations

The example model family is in `models/synthetic-renewal/`: dataset, policy and two algorithm configurations. Algorithm parameters and installed sklearn version are validated. The static examples match the committed dependency lock; refresh them deliberately when upgrading the algorithm library.

```sh
uv run --locked ml-delivery --workspace work/config-example prepare-demo
uv run --locked ml-delivery --workspace work/config-example run --model models/synthetic-renewal/logistic-regression.json --policy models/synthetic-renewal/policy.json --snapshot synthetic-v1-1500-7-db --run-id configured-logistic-1
```

Use Python's `run_experiment` API for the same workflow. `ml_framework.training.score_binary` accepts unlabeled feature/key data, using the fitted pipeline and the original model contract. It canonicalizes missing values and key order before scoring. Calling a raw sklearn estimator directly bypasses that public task boundary.

## What happens

1. Prepare 1,500 rows (the default `--rows`) with fixed seeds, numeric and categorical features, a timestamp and binary target. Write a CSV and a DuckDB source table.
2. Validate schemas/keys/types, canonicalize row order and publish separate create-only Parquet snapshots with equal logical digests. Record source/preparation identity and as-of/extraction times.
3. Split into 900 training, 300 validation and 300 reserved audit rows. Fit preprocessing and the chosen estimator only on training rows. The final audit labels are not used in model selection or reported as a final test score.
4. Fit a prior-probability dummy baseline on the same training set. Save exact baseline and candidate artifacts, then reload the candidate for batch scoring.
5. Calculate validation ROC AUC for both on identical inputs, and a paired bootstrap of the gain (the D3 promotion test of `models/synthetic-renewal/policy.json`: at least 100 events, a lower bound of at least 0.02 AUC). Record the policy comparison without activating a model. Draft lifecycle still blocks activation readiness.
6. Commit 1,500 predictions to DuckDB and the result to the SQLite control journal. Batch predictions cover all snapshot rows; scoring features does not consume their labels.

The 1,500-row demonstration produced validation ROC AUC **0.8737** for logistic regression and **0.8496** for random forest, versus **0.5** for the baseline. The validation panel has 157 positives and 143 negatives, so 143 events. The logistic regression's gain of 0.3737 has a bootstrap lower bound of 0.3413 (random forest: 0.3496, bound 0.3139), so both are `eligible`. The bootstrap's standard error, about 0.02 AUC, is where the minimum gain comes from. Those are synthetic validation results, not general algorithm rankings or business performance claims.

## Files in a runtime workspace

```text
analytics.duckdb        synthetic source and transactional prediction sets/rows
control.sqlite         schema version, logical runs and attempt journal
coordinator.lock       one owning process per workspace
sources/               fixture CSV
snapshots/<id>/        data.parquet and manifest.json
artifacts/<sha>.joblib  trusted local model bytes
```

Runtime files stay outside Git under ignored `work/`. Keep one coordinator per workspace. Read-only status uses SQLite; direct DuckDB write access from notebooks must not bypass coordinator ownership. Model artifacts use pickle-based joblib: load only this workflow's trusted local files. Hashes detect corruption, not malicious content or origin.

## Retries and recovery

The run ID binds model configuration, policy, exact snapshot manifest, runtime versions and source bytes. A completed repeat verifies artifacts/predictions and returns the same result without another attempt. A changed binding requires a new run ID. This is deliberately strict: after editing runtime source or upgrading dependencies, use a new run ID/workspace.

An interrupted/failed attempt remains visible. A later attempt reconciles content-addressed model files and same-run prediction rows. Identical writes are reused; conflicts fail. SQLite and DuckDB do not share a transaction; an interruption between their commits is covered by an integration test. A corrupted completed result fails verification and needs investigation rather than silently repairing history.

Use a new snapshot ID when rows, schema or preparation lineage changes. Existing snapshots remain readable after source updates. This demo does not schedule runs or choose an active model, and does not provide recovery from all possible filesystem/power failures, or establish source-level point-in-time correctness for arbitrary real data.
