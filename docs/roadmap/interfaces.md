# Consumer compatibility for 0.2

M04a records what callers use today. Keep these paths working while extracting smaller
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
uv run --locked python -m pytest -q tests/test_consumer_interfaces.py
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
