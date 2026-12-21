# Install and verify ML Framework 1.5.0

Use Python 3.12 and uv on a machine you control. The examples assume a
Bash or Zsh shell and a private directory on a local disk. On macOS,
install OpenMP with `brew install libomp`. Choose one setup below.

The GitHub tag is `v1.5`. All six Python packages use version `1.5.0`.
Choose the source checkout for the full set of examples and locked
dependencies. Choose wheels for a smaller installation. Both support the
[modular workflow](workflow.md), local jobs and verified reports.

## Run the examples from source

Use this option for the complete [user guide](README.md), including
territory assignment, cash flow and forecasting. To get the matching
source in a new directory, run
`gh repo clone Jon-275/ml-framework ml-framework-1.5 -- --branch v1.5 --depth 1`,
then `cd ml-framework-1.5`. Run `uv sync --locked` to create the project
environment in `.venv`
with the tested dependencies. Each tutorial starts in this directory.
Run `.venv/bin/ml-delivery --help` to check that the command is available.

Use a fresh workspace for each exercise. Keep one writer per workspace.
For your first run, follow the [renewal example](../README.md#try-a-renewal-model).

## Install the command line from wheels

Choose this option for tabular modeling without a source checkout. You
need GitHub CLI access to the [private download](https://github.com/Jon-275/ml-framework/releases/tag/v1.5),
`shasum` and a trusted dependency source or prepared cache.

Start in an empty directory. The first check verifies the checksum file
against the independent value below. The second verifies six wheels and
six source archives. Installation starts only after those checks pass.

```sh
gh release download v1.5 -R Jon-275/ml-framework &&
printf '%s  SHA256SUMS\n' 'f4b035f113a328cff2b10d1994c435a5ee5fdf3a78fe381ecf443868893a108a' | shasum -a 256 -c - &&
shasum -a 256 -c SHA256SUMS &&
uv venv --python 3.12 .venv &&
uv pip install --python .venv/bin/python \
  ./ml_adapters-1.5.0-py3-none-any.whl \
  ./ml_contracts-1.5.0-py3-none-any.whl \
  ./ml_delivery-1.5.0-py3-none-any.whl \
  ./ml_framework-1.5.0-py3-none-any.whl \
  ./ml_http-1.5.0-py3-none-any.whl \
  ./ml_reporting-1.5.0-py3-none-any.whl &&
uv pip check --python .venv/bin/python &&
.venv/bin/ml-delivery --workspace trial demo --algorithm logistic-regression --run-id first &&
.venv/bin/ml-delivery --workspace trial status --run-id first
```

Expect 13 checksum matches, compatible packages and `"state": "succeeded"`.
The demo writes synthetic data and model records to `trial`. Stop on a
checksum mismatch. Preserve the files for investigation and retry with
a trusted download in a fresh directory.

Keep all six packages at the same version. The commands install the tabular
tools. For forecasting or Jupyter, add `[forecast]`, `[notebook]` or
`[forecast,notebook]` to the end of the delivery wheel filename in the install
command and quote the entire argument. For the optional requests transport,
use `[requests]` on the adapters wheel. For a separate environment that only
renders approved reports, install just the contracts and reporting wheels.

## Protect a saved workspace

Stop workers before copying a workspace. Save the environment details and
all files, including hidden files. Test recovery with synthetic data first. Before resuming a saved job, reconcile the
request ID and any completed exports. If recovery is needed, restore the
matching environment and its stopped backup together. Follow the
[workspace recovery guide](workflow-recovery.md) for the checkpoint and
authorization procedure.

[Run the renewal workflow](workflow.md) · [Read the result](models.md) · [Workspace safety](operations.md)
