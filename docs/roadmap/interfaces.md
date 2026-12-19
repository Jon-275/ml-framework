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

The [interface tests](../../tests/test_consumer_interfaces.py) exercise help for all 34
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
