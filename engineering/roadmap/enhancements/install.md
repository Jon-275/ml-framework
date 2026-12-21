# Check the local 1.1.0rc1 packages

Use this guide on the exact clean candidate source with Python 3.12, uv,
the matching build tools and a prepared local cache. Keep a separate copy
of the reviewed manifest and its checksum. For 1.0.0 use checkout `81d93cf` with its
[original guide and pins](../stable.md). Never mix the two generations.

From the candidate checkout, build in a new private directory.

```sh
export UV_OFFLINE=1
uv sync --locked
.venv/bin/python scripts/verify_install.py
```

The final line names an inspection file. Set `build` to its enclosing
directory. Set `manifest` to the retained file and `sha256` to the digest
from the independent review. Run this check on the same platform.

```sh
.venv/bin/python -m scripts.check_enhancement "$build" "$manifest" --sha256 "$sha256"
```

Expect `Matched artifact set and all eight profile installations`. The
checker compares five source archives and both sets of wheels. It exports
the locked constraints and resolves each profile's exact package list for
the current host. Both installs of contracts, engine, tabular and forecast
must match. The check reads each environment's distribution metadata.
It assumes trusted local tools, software and files. Names and versions
alone cannot certify third-party package contents.

If a check fails, preserve the failed build. Verify the source revision,
platform, cache and manifest before rebuilding in a new directory. Stop
if any mismatch remains. Never replace expected values with the failing
build's own inventory.

For initial candidate preparation only, use `--record` instead of
`--sha256 "$sha256"` with a new output path. Treat this as a provisional
measurement. Have a separate reviewer reproduce it before retaining the
manifest for verification. No release, activation or consumer update follows
from a local match.

## Exercise the installed guides

After the inventory check above, reuse the same `build` directory. Run from
the matching checkout. No second build or network access is needed.

```sh
UV_OFFLINE=1 .venv/bin/python -m scripts.check_guides "$build"
```

The [runner](../../../scripts/check_guides.py) starts each workflow in an
empty temporary directory. It uses the installed Python and `ml-delivery`
executables in place of the checkout launchers. Each build runs the
[five walkthroughs](../../onboarding.md), the expense comparison and the
first classifier. The runner checks reviewed shell blocks for changes and
executes fixed commands. Review any changed block against the runner and
repeat both builds' walkthroughs before accepting a new checksum.

Expect `All installed guide checks passed`. Confirm both `direct` and
`rebuilt` show two engine tests, one profiling test and both completion
lines. A failed check leaves the rehearsal incomplete. Check the input
revision and the failing example before retrying. Never remove files
from an operator's workspace to reproduce the recovery test.

With packages from `c116a53`, both local runs rejected the wrong digest,
revision, numeric grouping and 96-row forecast. Each corrected example
passed. The expense example withheld a recommendation despite a gain of
3 USD. The first classifier was eligible. AutoARIMA recorded six fit
warnings per horizon on each build. The day-ahead AutoETS run retained
the baseline and replayed exactly. After a missing export stopped inspection,
two recovery attempts returned the original sealed bytes. See the
[verification record](evidence.md) for task revisions. This exercise
checks the examples and does not replace independent package verification.

## Upgrade and restore a disposable generation

Use absolute directory paths. Set `previous` to the retained 1.0.0 build
with the original constraints, direct files and rebuilt wheels. Set the
other variables as above. Use trusted local packages and an independently
reviewed manifest. The drill has no workspace argument.

```sh
UV_OFFLINE=1 .venv/bin/python -m scripts.check_generation "$previous" "$build" "$manifest" --sha256 "$sha256"
```

Expect `Upgrade, prior-pair restore and current reopen passed`. A failure
blocks qualification. Check both manifests, the local wheel cache and
the matching source. Recreate the drill from the original inputs.
The temporary workspaces are discarded. Never open upgraded data with
old software.

The first drill at `4774ab8` used the build from `394c81f` with a provisional
manifest. This exercised the procedure before the final source freeze.

- The original tabular install, its in-place upgrade and a second 1.0.0
  install each matched all 36 expected distributions. Both generations
  retained the original binary run, active release, 60 reserved claims
  and spent synthetic approval. The new run had a distinct runtime and
  its own inventory. The historical run had none.
- Both 12-row seals remained readable on the upgraded copy. Removing the
  new export and recovering by plan reproduced its exact bytes.
- The first worker recorded its effect, then stopped before completion.
  Each copy expired the first lease, rejected stale authority and finished
  on the second attempt. The shared synthetic receiver recorded three
  calls and one durable receipt. A real receiver must enforce its own
  idempotency key.
- Restoring the prior backup with the prior software left both the backup
  and the new generation unchanged. Reopening the new generation
  confirmed the run, seals, inventory and job again.

This covers a stopped local copy, a synthetic clock and an isolated
destination. It provides no guarantee for power loss or remote delivery.

## Freeze the local candidate

Use the clean N14a commit named by the [task register](tasks.csv) in the
completed integration checkout. Evidence added later belongs to the
integration record. Check out the exact source in a separate worktree
before following this guide. Confirm the full revision against the
retained manifest. Do not move an existing tag.

The proposed `ml-contracts`, `ml-framework`, `ml-adapters`, `ml-http`
and `ml-delivery` packages all use `1.1.0rc1`. The local qualification
environment is macOS 26.7.3 arm64 with CPython 3.12.16, Clang 23.1.3,
uv 0.13.6, Hatchling 1.33.0, packaging 26.3 and Devloop 0.15.0.
The lock SHA-256 is
`08458ca000d3b1788acf65138c17c5282fe4f1d01db1827a4e6bdfed3d1b0d77`.
The external constraints export still has SHA-256
`97168f8fc6708348d6b92625389ab654f93e7685e36ff9c6b73825892d4e3270`.

Require the full offline Devloop run, separate change-size checks and
the five council reviews. Reuse the fresh build from that run for
manifest verification, guide replay and paired recovery. An independent
reviewer must check the actual packages and repeat the exercises.
A changed source or failed comparison reopens affected work.
Local qualification confers no publication, live or consumer authority.
