# Verify an archived ML Framework 1.1.0 installation

For new installations, use the [current release](../releases/stable.md).
The 1.1.0 download and tag have been retired. Use this procedure only
with a retained copy of the original files.

Use Python 3.12 and uv. On macOS install the OpenMP runtime with
`brew install libomp`. Keep one trusted local writer. The
[1.x support policy](../stable.md) and [compatibility rules](../interfaces.md)
continue to apply. Leave 1.0.0 environments and their backups intact.

## Install the release

Copy the five 1.1.0 wheels, five source archives and `SHA256SUMS`
from your archive into a new empty directory. Check the SHA-256 of the checksum file against the reviewed
[1.1.0 record](1.1.0.md) before running these commands. Only use files from a trusted source.
The record and manifest follow the package commit in Git history.

From that directory, check the ten files and install the tabular
profile in a fresh environment. The example assumes a trusted dependency
source or prepared cache.

```sh
shasum -a 256 -c SHA256SUMS &&
uv venv --python 3.12 .venv &&
uv pip install --python .venv/bin/python \
  ./ml_contracts-1.1.0-py3-none-any.whl \
  ./ml_framework-1.1.0-py3-none-any.whl \
  ./ml_http-1.1.0-py3-none-any.whl \
  ./ml_adapters-1.1.0-py3-none-any.whl \
  ./ml_delivery-1.1.0-py3-none-any.whl &&
uv pip check --python .venv/bin/python &&
.venv/bin/ml-delivery --workspace trial demo --algorithm logistic-regression --run-id first &&
.venv/bin/ml-delivery --workspace trial status --run-id first
```

Expect ten matches, compatible packages and a succeeded synthetic run.
Stop before installation if any file fails verification. Use only the matching
1.1.0 versions of ml-contracts, ml-framework, ml-http, ml-adapters and
ml-delivery. Forecasting requires the ml-delivery forecast extra. Consumers
using the requests transport also need the ml-adapters requests extra.
The simple install can resolve newer external dependencies. Use the
locked procedure below to reproduce the reviewed installations.

## Repeat the offline checks

Use a separate clean checkout of the original package source at
`6c350c30d06393a88f7e390a8c6f24def2435f41`.
Use the reviewed environment and a prepared uv cache. Set `manifest` to
the absolute path of `docs/roadmap/enhancements/1.1.0.json` from main
outside this checkout. Set `sha256` to the independent digest in the
[1.1.0 record](1.1.0.md). Keep the prior release and candidate manifests separate.

```sh
export UV_OFFLINE=1 &&
uv sync --locked &&
.venv/bin/python scripts/verify_install.py
```

Set `build` to the absolute directory containing the printed inspection
file. Set `previous` to the verified 1.0.0 build directory including
both wheel sets, the archives and the constraints file.

```sh
.venv/bin/python -m scripts.check_enhancement "$build" "$manifest" --sha256 "$sha256" &&
.venv/bin/python -m scripts.check_guides "$build" &&
.venv/bin/python -m scripts.check_generation "$previous" "$build" "$manifest" --sha256 "$sha256"
```

Expect `Matched artifact set and all eight profile installations`,
`All installed guide checks passed` and
`Upgrade, prior-pair restore and current reopen passed`.
Preserve a failed build. Check the revision, host, pins and cache before
repeating in a new directory. Never replace the reviewed pins with a
failed build's measurements.

## Upgrade or restore

Stop all writers and back up the whole workspace together with the matching
software. Upgrade a disposable copy first. Use fresh training IDs because
the new runtime has a different identity. Keep historical receipts and
[recover sealed reports](../../comparison.md#recover-a-missing-audit-report)
by plan ID. Missing legacy reports cannot be reconstructed from claims.

For rollback, preserve the failed copy and restore the prior environment
with its complete prior backup in isolation. Never open upgraded data with
older software. Check receipts at each destination before retrying work.
A receiver must deduplicate repeated requests. No live system is needed
for these checks.
