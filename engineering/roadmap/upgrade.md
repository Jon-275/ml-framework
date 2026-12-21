# Rehearse the 0.2 upgrade

On December 19, 2026 UTC, an automated release rehearsal used GTM Toolkit `1f04451d`
and framework `f48dd0c` on Python 3.12.16. The original GTM checkout vendors ML
0.1.0 at `3350a5b`. This trial used the five 0.2.0.dev0 packages together. A separate
[0.1.2 rehearsal](0.1.2.md) covers the 0.1.1 workspace.

**Do not install 0.2 into the existing GTM environment.** Its requirements exclude 0.2.
A workspace lock can succeed despite this conflict. Review the consumer change separately
and repeat the trial on the actual release. Other combinations, including mixed 0.1 and
0.2 packages, have no support from this test.

## Verify the packages first

From a synced framework checkout run `uv run --locked python scripts/verify_install.py`.
Keep the printed inspection file. The direct and source-rebuilt wheel sets matched
byte for byte. Both passed contracts, engine, tabular and forecast checks. The three
profiles containing the engine replayed the same development report and rejected a
different digest. Both full profiles also refused a missing observation claim.

In both forecast installations, add the matching local `ml-adapters[requests]` wheel
using the exported constraints. Run `uv pip check`, then resolve every name in the
[import inventory](interfaces.md) with that environment’s `python -I`. All 171 resolved.
Both minimal builds reproduced the [budget example](pilots.md) with its blocker.

From outside the checkout, use strict mypy with a clean configuration, no source
path overrides and `--python-executable` pointing at each test environment. Check
`assert_type(compare(plan, rows), Assessment)` using the delivery imports and
`plan, rows = example()`. This passed on the original, proposed and restored GTM
environments and both full builds. On both minimal builds the corresponding
`ml_framework.assessment.inspect_report` call returned the declared type.
Switching the plan and rows and supplying an integer digest raised three type errors.

## Rehearse in a disposable GTM worktree

Use only synthetic inputs, an offline dependency cache and an independent test workspace.
Save the original manifests, release pin and lock. First verify the original pin, sync the
environment, run the eight release tests and seal the synthetic [example](../comparison.md).
Set `ML` to the absolute framework checkout and `CANDIDATE` to the full Git revision.
The importer replaces the disposable vendored sources.

```sh
.venv/bin/python scripts/ml_release.py --source "$ML" --update "$CANDIDATE"
uv lock --offline
uv sync --offline --locked --all-packages
uv pip check --python .venv/bin/python
```

The last command correctly failed with 11 incompatible requirements, despite successful
locking and syncing. A separate offline dry run installing the local contracts wheel
with `ml-contracts>=0.1,<0.2` also failed resolution. Three optional analytics requirements
raise the total to 14. Review base and optional lists in all five GTM package manifests.

In the trial only, replace `>=0.1,<0.2` on those 14 ML requirements with
`>=0.2.0.dev0,<0.3`. Preserve extras, GTM requirements and unrelated versions.
Repeat the lock, sync and package check. Verify the pin with the importer without
`--update` and check each module’s source path and version against installed metadata.
The check passed for 169 installed distributions. Both scheduled jobs had one provider
each from gtm-models. The [selected GTM suite](0.1.2.md) passed 583 tests with 11
warnings about SHAP output shape, feature names and logistic penalty settings.

## Roll back

Use the importer with the saved original revision. Restore the five manifests,
regenerate the lock offline and compare both lock files with the originals. Recreate
the environment from the restored lock, run the package check and verify the pin.
Both files matched byte for byte, all eight release tests passed again and the checkout
was clean. On the proposed and restored versions, inspection returned the original
report, all 12 claims survived and a second evaluation was refused.

For a real recovery, stop workers and restore the matching environment, data, artifacts
and receipts as a unit. This trial read a legacy seal. It did not downgrade state created
by a newer writer. Start new training runs with fresh IDs after an upgrade.
