# Install and verify ML Framework 1.4.0

Use Python 3.12, uv and a trusted dependency source or prepared cache.
On macOS install the OpenMP runtime with `brew install libomp`.
The [1.x support policy](../stable.md#decision-and-support) covers one
trusted local operator and one writer at a time.

## Try the installed CLI

Start in a new empty directory. Use GitHub CLI with access to the private
[1.4.0 release](https://github.com/Jon-275/ml-framework/releases/tag/v1.4.0).
Check the checksum file against the independent digest in the
[qualification record](1.4.0.md) before trusting the ten package files.

```sh
gh release download v1.4.0 -R Jon-275/ml-framework &&
printf '%s  SHA256SUMS\n' '9cd72f86a5c3f5fe3f21d7bc372ab691e4b981b75c2b98f8f0e671628541bce7' | shasum -a 256 -c - &&
shasum -a 256 -c SHA256SUMS &&
uv venv --python 3.12 .venv &&
uv pip install --python .venv/bin/python \
  ./ml_adapters-1.4.0-py3-none-any.whl \
  ./ml_contracts-1.4.0-py3-none-any.whl \
  ./ml_delivery-1.4.0-py3-none-any.whl \
  ./ml_framework-1.4.0-py3-none-any.whl \
  ./ml_http-1.4.0-py3-none-any.whl &&
uv pip check --python .venv/bin/python &&
.venv/bin/ml-delivery --workspace trial demo --algorithm logistic-regression --run-id first &&
.venv/bin/ml-delivery --workspace trial status --run-id first
```

Expect eleven successful checksum checks, compatible packages and a
synthetic run with `"state": "succeeded"`. Stop on any mismatch. Preserve
the directory for diagnosis and retry in a fresh location.

Use the same version of ml-contracts, ml-framework, ml-http, ml-adapters
and ml-delivery. Forecasting needs the ml-delivery forecast extra. The
requests transport needs the ml-adapters requests extra. The example above
installs the tabular profile and allows external dependency versions to
vary. For the locked checks, use a clean checkout of `v1.4.0`, run
`uv sync --locked` and `.venv/bin/python scripts/verify_install.py`.
Keep the entire directory containing the printed `inspection.json` file. Follow the
[paired verification steps](1.4.0.md#check-a-retained-build) with the
verified 1.3.0 build and the [1.4.0 manifest](1.4.0.json) from main.
The manifest and local qualification record follow the tagged source.

## Rehearse territory planning

Run the [allocation example](../../allocation.md) from the `v1.4.0`
source checkout. The wheels omit the example. Use a fresh disposable
receiver because earlier draft databases lack the original approval binding.
The synthetic swap balances two books and restores their original owners.
It establishes neither sales lift nor permission to change live assignments.

## Upgrade and recover

Stop writers and retain the complete prior environment and workspace.
Test on a copy. The rehearsals cover adjacent releases in the table below,
starting from [1.1.0](../enhancements/stable.md). Check each applicable
migration record before proceeding.

- Reconcile original keys, time membership and forecast grids. A digest
  cannot recover a rounded identifier.
- Read prior forecasts by original operation ID and binding. Historical
  support may be unknown. Use a successor model version and resolve the
  factory again for a new fit.
- Reconcile approvals, spent claims and destination receipts. Deduplicate
  notifications by ID because a lost reply can cause another delivery.

On failure, isolate the copy. Restore the prior software with its entire
untouched backup in a separate location. Never open upgraded data with
older software. Keep writers stopped if inventory, pins, jobs, activation
or delivery records disagree.

## Verified releases

Each tag identifies the exact source used to build five wheels and five
source archives. The linked records describe local checks before publication.
Their references to 1.1.0 as current reflect that earlier date.

| Download | Build | Integration | Qualification and migration |
| --- | --- | --- | --- |
| [v1.1.1](https://github.com/Jon-275/ml-framework/releases/tag/v1.1.1) | [`570c258`](https://github.com/Jon-275/ml-framework/commit/570c2580de4ca3b8d87c0e688ccd76bbe89d5a0c) | [#19](https://github.com/Jon-275/ml-framework/pull/19) | [1.1.1 record](1.1.1.md) |
| [v1.2.0](https://github.com/Jon-275/ml-framework/releases/tag/v1.2.0) | [`af50eb5`](https://github.com/Jon-275/ml-framework/commit/af50eb58fda2e321b206d31fc2bd97e3fa684620) | [#20](https://github.com/Jon-275/ml-framework/pull/20) | [1.2.0 record](1.2.0.md) |
| [v1.3.0](https://github.com/Jon-275/ml-framework/releases/tag/v1.3.0) | [`d44fc2e`](https://github.com/Jon-275/ml-framework/commit/d44fc2e4de089c214f1ac4a0fbbd478e47c1e7c3) | [#21](https://github.com/Jon-275/ml-framework/pull/21) | [1.3.0 record](1.3.0.md) |
| [v1.4.0](https://github.com/Jon-275/ml-framework/releases/tag/v1.4.0) | [`b54e6b6`](https://github.com/Jon-275/ml-framework/commit/b54e6b68f2ef4bc6537cfed663e54ec0efafd5cf) | [#22](https://github.com/Jon-275/ml-framework/pull/22) | [1.4.0 record](1.4.0.md) |
