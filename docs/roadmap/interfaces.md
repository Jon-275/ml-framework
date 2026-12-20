# Consumer compatibility

## Check a 1.x caller before changing an interface

Follow the [1.x support policy](stable.md). Look up the module and name in the
[1.0.0 call signatures](../../tests/fixtures/calls-1.0.tsv). The source column
distinguishes 118 calls from guides and their Python examples from ten additional
calls traced to the consumer import inventory. The latter include `run_tabular`
and `runtime_digest`. Keeping a caller working grants no new support commitment.
The separate inventory below also checks names that have no signature fixture.

The [baseline tests](../../tests/test_compatibility_baseline.py) compare argument
names, order, positional and keyword rules, and defaults against the package
sources at `ef80989`. They exclude type annotations. They also read a historical
release, check model and receipt digests, restore omitted defaults and reject a
classifier without the predict capability. During model preparation a nested
list or dictionary edit changes the digest. Keep the original JSON to reproduce
the earlier value. This check makes no claim about an in-flight training job.

Run the commands below in the locked checkout. If a check fails, compare the
reported call or saved record with the original version before changing code.
Keep the original fixtures for replay. A new release needs its own evidence.

## Bind a model for training

Finish editing the model before entering `run_experiment`, `run_tabular` or
`run_forecast`. The runner takes a validated JSON snapshot before binding a
run. Each registered factory receives a separate algorithm copy. Estimator
arguments and deferred forecast settings also keep private nested values.
A provider may consume or modify its own copy. Keep the exact submitted JSON
for retries. Use a fresh run ID after changing a parameter or runtime.

The [configuration tests](../../tests/test_configuration_snapshot.py)
check the stored binding, receipt and fitted estimator after a factory removes
a nested setting. If the digests disagree, preserve the workspace and the
submitted JSON and withhold the result. Reconcile with the
[recorded run](storage.md#trace-a-saved-experiment) before retrying.

To rehearse an interrupted submission in disposable workspaces, run
`.venv/bin/python -m pytest -q tests/test_submission_identity.py` in the
locked checkout. The [submission tests](../../tests/test_submission_identity.py)
cover classification, regression, clustering and forecasting. Expect a retry
from the original JSON to match the interrupted fit's prediction digest.
Changing a parameter or the runtime source prevents replay under that run ID.
The four saved 1.0 model contracts retain their original hashes.

## Earlier 0.2 inventory

M04a recorded the original caller paths. Keep these paths working while extracting smaller
modules. A change to a path needs an old-to-new example, a supported transition period
and a test of both imports. The inventory does not make every internal helper a public API.

## Python imports

The [import fixture](../../tests/fixtures/consumer-imports.csv) lists 171 distinct
module and name pairs in 43 modules. It covers the five ML distributions. Regenerate
the inventory from GTM Toolkit revision `1f04451d` and the
[expense example](../../examples/compare_predictions.py) when adopting another revision.

- Read Python files under `packages/gtm_*/src` and `scripts` in the GTM checkout, plus
  the expense example in this checkout. The original scan covered 274 files.
- Use Python's syntax tree to collect absolute imports starting with `ml_`. For each
  `from` import keep the original symbol before any alias. For plain module imports keep
  the module. Sort and deduplicate each list. The plain import of `ml_contracts.sqlite`
  is already covered by its named import. Review additions and removals before updating
  the fixture. This scan excludes calls assembled dynamically, tests and vendored code.
- Preserve existing imports for the next migration. Keep convenience imports such as
  `ml_framework.validation` accessible through their original package. Treat example
  loaders under `ml_delivery` as compatibility paths until the consumer owns its data
  adapters. The one private import, `ml_adapters.requests_transport._restore_on_release`,
  is re-exported by the GTM transport module. Move its callers to the public transport
  or define a tested public replacement before retiring that alias.
- Keep database connections out of analytical code. The GTM consumer imports both the
  SQLite helper and DuckDB adapter. Preserve the existing readers independently of the
  [storage choice](storage.md).

## Command line and data formats

The [interface tests](../../tests/test_consumer_interfaces.py) exercise help for all 35
current `ml-delivery` commands. Help checks that the names resolve without executing a job.
The tests also parse a new workspace’s `schedule-status` output, check that
`ml-contracts validate model` grants no activation, and compare `ml-contracts schema forecast` with the
packaged schema. Use [the install checks](../../scripts/verify_install.py) for built packages.
The consumer’s install probes additionally exercise `demo` and `tabular-run`.

Run from the framework root after syncing the locked development environment.

```sh
uv run --locked python -m pytest -q tests/test_consumer_interfaces.py \
  tests/test_compatibility_baseline.py tests/test_previous_release.py \
  tests/test_configuration_snapshot.py
uv run --locked python scripts/export_schemas.py --check
```

A missing name, command or changed JSON expectation needs an explanation before migration.
Run against the existing and proposed versions in separate environments. The
[upgrade rehearsal](upgrade.md) covers GTM's version limit and rollback. The original
consumer remains pinned.

## Which inspection to use

Use [development replay](../comparison.md) with the two base engine and contract
wheels. The new `inspect_report` function needs the original plan, predictions and
a separately retained digest. It has no access to a workspace. For a reserved panel
use the existing delivery CLI or `inspect_result` with the workspace and result digest.

On December 19, 2026 UTC an automated check of `f48dd0c` added one deliberate import
at a time to a temporary engine module and ran `lint-imports --no-cache`. The rules
rejected delivery assessment, adapters, HTTP, the SQLite helper and the contracts CLI.
The clean engine passed. These rules check static imports between the named modules.

## Find the test for a changed call

Use these checks for the 1.1.0 guides and the code behind them. Run
`.venv/bin/python -m pytest -q` with the linked test file from the locked
checkout. The [support policy](stable.md) still defines which calls are
public. This list also names helpers so a maintainer can trace a failure.

| Action and calls | Tests |
| --- | --- |
| Compare predictions with `example`, `compare` and `inspect_report`. Reopen a `frozen_panel`. | [Examples](../../tests/test_onboarding.py), [panel identity](../../tests/test_assessment_engine.py) |
| Check `describe_panel`, `describe_promotion` and `EvidenceDescriptor.require_match`. | [Evidence descriptions](../../tests/test_evidence_descriptor.py) |
| Compare `forecast_gain` with `review_forecast` under a `ForecastSupportPlan`. Read `ForecastReview.status`. | [Original calculation](../../tests/test_promotion_evidence.py), [support and withholding](../../tests/test_forecast_support.py) |
| Check `describe_groups`, `GroupLoss`, `GroupReport`, `GroupPolicy`, `review_groups`, `GroupReview` and `group_brief`. | [Group assessment](../../tests/test_group_assessment.py) |
| Replay `Fact` and `Query` with `build_history`, `HistoryRecipe` and `build_recipe_history`. | [Correction and revision refusal](../../tests/test_onboarding.py) |
| Seal a delivery `example` with `freeze` and `evaluate`. Check `inspect_result` and `recover`. | [Interrupted writes and recovery](../../tests/test_audit_recovery.py), [installed commands](../../scripts/check_guides.py) |
| Check `SnapshotStore`, `keys`, `synthetic_dataset`, `prepare_demo` and `score_active`. | [Snapshots](../../tests/test_m2_data_roundtrip.py), [row identity](../../tests/test_reconciliation.py), [inputs and scoring](../../tests/test_release_authority.py), [demo](../../tests/test_m1_activation_and_install.py) |
| Check `prepare_forecast_demo`, `forecast_model`, `BacktestPlan`, `Forecaster.fit` and `Forecaster.predict`. | [Forecasts](../../tests/test_forecasting.py), [commands and replay](../../tests/test_forecast_cli_ux.py) |
| Record `RuntimeInventory` and `AttemptInventory` with `reviewed_lock` and `capture_inventory`. | [Capture](../../tests/test_run_inventory.py), [metadata](../../tests/test_inventory_metadata.py) |
| Check `Execution.finish`, `RunJournal.finish`, `saved_run` and `saved_inventory`. | [Commit and retry](../../tests/test_inventory_commit.py) |
| Check `Grant`, `review`, `InventoryGrant`, `review_inventory`, `InventoryReview`, `inspect_inventory`, `compare_inventory` and `inspect_run`. | [Access](../../tests/test_review_access.py), [inventory review](../../tests/test_inventory_review.py), [saved run](../../tests/test_run_evidence.py) |
| Follow `AlgorithmSpec.fit_copy`, `ModelContract.submitted_copy`, `contract_overrides`, `make_model`, `make_forecaster` and `build_with_factory` into `run_experiment`, `run_tabular` and `run_forecast`. | [Parameter copies](../../tests/test_configuration_snapshot.py), [submitted models](../../tests/test_submission_identity.py) |
| Plan a `Schedule` with `due_on`, `first_due`, `next_due` and `occurrence_id`. Check `discover_job_runners` and `job_providers.inventory`. | [Calendar](../../tests/test_scheduler_planning.py), [job providers](../../tests/test_job_providers.py) |
| Check `code_digest`, `is_library`, `library_class` and `source_digest` through `factory_fingerprint` and `registered_fingerprint`. Repeat `register_algorithm`, `resolve` and `unregister_algorithm`. | [Provider identity](../../tests/test_provider_baseline.py), [registration](../../tests/test_estimator_providers.py), [factory runs](../../tests/test_factory_plugin_runs.py) |

Run the [installed guide checks](enhancements/install.md#exercise-the-installed-guides)
to check the commands against both builds.

### Check the scoring client and optional provider

For a matched development installation, run the
[frozen import client](../../tests/test_consumer_interfaces.py) with
`python -BI tests/test_consumer_interfaces.py bare` in the tabular environment.
It checks the saved import surface except the optional transport, verifies
the expected missing dependency and reads schedule status in a new workspace.
Run the same command with `requests` in place of `bare` after installing the
matching adapters requests extra. That path also opens and closes a local
session without sending a request. These are compatibility checks against the
saved calls. They do not change a consumer pin.

The [installed estimator trial](../../tests/test_estimator_wheel.py) runs a
disposable provider wheel in isolated processes using the locked development
dependencies. Removing the provider must direct the operator to inspect the
environment. Changing a constructor default must invalidate the old runtime
binding even when the explicitly configured offset gives identical predictions.
Reinstall the reviewed version and restart before reusing a job ID. The
[scoring walkthrough](../onboarding.md#score-eight-new-accounts) verifies the
separate model activation and batch recovery path.
