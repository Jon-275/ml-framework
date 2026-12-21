# Install and verify ML Framework 1.4.0

Use Python 3.12 and uv on a machine you control. The examples assume a
Bash or Zsh shell and a private directory on a local disk. On macOS,
install OpenMP with `brew install libomp`. Choose one setup below.

The wheel commands below install the published package set. Use the **source checkout**
for the development [modular workflow](workflow.md), including the notebooks,
local jobs, monitoring and separate reporting package. Keep these environments
and their workspaces separate. No live AI client is required.

## Run the examples from source

Use this option for the complete [user guide](README.md), including
territory assignment, cash flow and forecasting. Start in the repository
root. Run `uv sync --locked` to create the project environment in `.venv`
with the tested dependencies. Each tutorial starts in this directory.
Run `.venv/bin/ml-delivery --help` to check that the command is available.

Use a fresh workspace for each exercise. Keep one writer per workspace.
For your first run, follow the [renewal example](../README.md#try-a-renewal-model).

## Install the command line from wheels

Choose this option for tabular modeling without a source checkout. You
need GitHub CLI access to the [private download](https://github.com/Jon-275/ml-framework/releases/tag/v1.4.0),
`shasum` and a trusted dependency source or prepared cache.

Start in an empty directory. The first check verifies the checksum file
against the independent value below. The second verifies five wheels and
five source archives. Installation starts only after those checks pass.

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

Expect 11 checksum matches, compatible packages and `"state": "succeeded"`.
The demo writes synthetic data and model records to `trial`. Stop on a
checksum mismatch. Preserve the files for investigation and retry with
a trusted download in a fresh directory.

Keep all five packages at the same version. The wheel command installs
the tabular tools. Forecasting requires the `forecast` extra of
`ml-delivery`. The optional requests transport uses the `requests`
extra of `ml-adapters`. The source setup above is the simplest way to
reproduce the examples with their exact external dependencies.

[Read the result](models.md) · [Workspace safety](operations.md)
