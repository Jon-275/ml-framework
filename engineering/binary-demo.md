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

## Try a local activation

Run the explicit model example above in a disposable workspace. Inspect the comparison and baseline first. A statistically eligible draft still cannot become active. To test a reviewed reference, create a separate development contract that pins its exact SHA-256 digest.

```sh
set -eu
ws=work/config-example
draft=models/synthetic-renewal/logistic-regression.json
policy=models/synthetic-renewal/policy.json
candidate="$ws/development.json"
set -C
uv run --locked ml-delivery --workspace "$ws" freeze-reference \
  --model "$draft" --policy "$policy" --run-id configured-logistic-1 > "$candidate"
uv run --locked ml-contracts validate model "$candidate"
```

Review the saved contract and check the reference against the draft result's baseline artifact. Then train and activate the development contract under a new run ID.

```sh
uv run --locked ml-delivery --workspace "$ws" run --model "$candidate" \
  --policy "$policy" --snapshot synthetic-v1-1500-7-db --run-id reviewed-1
uv run --locked ml-delivery --workspace "$ws" activate --model "$candidate" \
  --policy "$policy" --run-id reviewed-1
uv run --locked ml-delivery --workspace "$ws" active-model --model-id synthetic-renewal
```

Repeat the activation with the same arguments. The original receipt should return and generation should stay at 1. The same reference workflow works with `tabular-run` for regression and `forecast-run` for forecasting. Clustering stays diagnostic. The Python equivalent is `ml_delivery.releases.freeze_reference(workspace, draft, policy, run_id)`.

For the first activation, the run's baseline bytes must match the frozen digest. For later challengers, keep that original digest and compare with the active incumbent on the new panel. A historical replay needs a reference frozen on its initial released observations. An automatic schedule using a draft will fail activation. A disabled policy allows training without activation.

Use only trusted local artifacts. Pinning a digest detects changes. It grants no production approval. Stop all workers sharing the control database before upgrading them together. Preserve the old workspace and receipts. If an existing draft is active, scoring stops and `active-model` shows a warning. Restore an eligible predecessor with `rollback --model-id synthetic-renewal --operation-id restore-1` in the same workspace. If there is no verified predecessor, keep scoring stopped, retain the old workspace for audit and rebuild in a fresh workspace.

### Recover from a frozen baseline alert

If a first scheduled run starts late, the training window may have advanced since
you froze the reference. The resulting baseline may have different bytes. The
scheduler records a final `alert` for this occurrence and leaves the active
version unchanged. Later scheduled dates remain enabled.

Pause the schedule with `schedule-pause` and check `schedule-status` for the
snapshot ID. If there is no incumbent, train a draft on the intended snapshot,
review its baseline and use `freeze-reference` as above. For replay, activate
on that same snapshot before advancing to later dates. If an incumbent already
exists, use its original baseline digest. Update the schedule with
`schedule-add --replace` and verify the next run. Never change a digest just
to clear an alert.
