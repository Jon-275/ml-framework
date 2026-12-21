# ML Framework

Use ML Framework to answer a practical question with data. Does a new model
beat the rule you use today, and is the improvement large enough to act on?
Run a comparison locally, inspect the evidence and save the result for review.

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

## Choose a workflow

| I want to… | Start here |
| --- | --- |
| Check a file and export predictions | [Prepare data](docs/data.md) |
| Score accounts before outcomes arrive | [Score a batch](docs/lab.md#score-eight-new-accounts) |
| Quantify improvement and uncertainty | [Compare predictions](docs/compare.md) |
| Estimate electricity demand | [Forecast a day or a week](docs/forecast.md) |
| Prioritize outreach or compare cash flows | [Make a business comparison](docs/decisions.md) |
| Draw territories and assign owners | [Balance account coverage](docs/territories.md) |
| Review a result or recover a run | [Operate a workspace](docs/operations.md) |

[Install and verify ML Framework 1.4.0](docs/install.md) · [User guide](docs/README.md)

Use one trusted operator and one writer per local workspace. The examples
use synthetic data. They send no customer messages and change no live records.
