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
