# ML Framework

Build and evaluate models on your own machine. Compare a candidate with the
rule you use today, score new observations and reopen the evidence behind a
decision. Work in Python, Jupyter or the command line using the same saved
design and local workspace.

[Install and verify ML Framework 1.5.1](docs/install.md) · [User guide](docs/README.md) · [Run a YAML workflow](docs/workflow.md)

Start with a decision. Would a model identify more accounts at risk of
leaving than your current rule? Test both on the same accounts, compare
the results and keep the evidence for review.

## Try a renewal model

Start in a clean source checkout with Python 3.12 and uv. On macOS, install
OpenMP with `brew install libomp`. The commands below fit a classifier
to synthetic accounts and save the run in `work/demo`.

```sh
uv sync --locked
uv run --locked ml-delivery --workspace work/demo demo --algorithm logistic-regression --run-id first
uv run --locked ml-delivery --workspace work/demo status --run-id first
```

Look for `"state": "succeeded"`. That confirms the run finished. To judge
the model, compare its validation score with the baseline and read the
decision separately. [Interpret the renewal result](docs/models.md).

## Work with a saved design

Follow the [renewal walkthrough](docs/workflow.md) to create `model.yaml`,
check which rows are eligible, fit a model and read the Markdown or JSON
report. Reopen that run from a notebook by its request ID. Change the design
and submit a separate job to compare results without overwriting the first run.

| Notebook | What you can do |
| --- | --- |
| [Start](examples/notebooks/start.ipynb) | Check the data and preview a change before fitting. |
| [Renewal](examples/notebooks/renewal.ipynb) | Fit locally, inspect the baseline and confidence bound, then reconnect to the saved run. |
| [Monitor](examples/notebooks/monitor.ipynb) | Score eight new accounts and check how the inputs and scores have shifted. |

[Choose a model and edit YAML](docs/design.md) · [Read a report](docs/reports.md) · [Use an AI assistant](docs/skills.md)

## Choose a workflow

| I want to… | Start here |
| --- | --- |
| Run a job on a daily schedule | [Register, inspect and stop a local schedule](docs/workflow-schedules.md) |
| Investigate a change in the scoring population | [Monitor scores and inputs](docs/monitor.md) |
| Check a file and export predictions | [Prepare data](docs/data.md) |
| Score accounts before outcomes arrive | [Score a batch](docs/lab.md#score-eight-new-accounts) |
| Quantify improvement and uncertainty | [Compare predictions](docs/compare.md) |
| Estimate electricity demand | [Forecast a day or a week](docs/forecast.md) |
| Prioritize outreach or compare cash flows | [Make a business comparison](docs/decisions.md) |
| Draw territories and assign owners | [Balance account coverage](docs/territories.md) |
| Review a result or recover a run | [Operate a workspace](docs/operations.md) |

## Scope and support

This open-source release is for local use with one trusted operator and
one writer per workspace. Use only data, code and models you trust. Review
the [dependency advisories](SECURITY.md#dependency-advisories) before installation.

The examples use synthetic data. They send no customer messages and change
no live records. A successful example does not establish production readiness,
AI client compatibility or a business return.

[What changed](CHANGELOG.md) · [Contribute](CONTRIBUTING.md) · [Report a security issue](SECURITY.md) · [Apache 2.0 license](LICENSE)
