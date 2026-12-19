# Check the local 1.1.0rc1 packages

Use this guide on the exact clean candidate source with Python 3.12, uv,
the matching build tools and a prepared local cache. Keep a separate copy
of the reviewed manifest and its checksum. For 1.0.0 use its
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
