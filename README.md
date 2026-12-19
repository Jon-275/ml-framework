# ML Framework

Train a model, compare it with a baseline and save the evidence behind the result.
The framework runs locally with Python 3.12. It supports classification, regression,
clustering and time series forecasting. GTM Toolkit is one consumer.

## Start with data quality

For a new tabular dataset, [inspect the input and explore training rows](docs/profile.md).
Resolve structural errors and reconcile counts before freezing. Run `profile-data`
before fitting. Review missing features, entity coverage and class support while
keeping later outcomes sealed. The demonstration below uses synthetic data.

Already have predictions? [Compare two methods on matched observations](docs/comparison.md)
using the engine alone. The [expense example](examples/compare_predictions.py) shows
why a lower error can still leave too little evidence.

## Run a first model

Install uv and Python 3.12. On macOS, install the OpenMP runtime with
`brew install libomp`. From the repository root, run these commands.

```sh
uv sync --locked
uv run --locked ml-delivery --workspace work/demo demo --algorithm logistic-regression --run-id first
uv run --locked ml-delivery --workspace work/demo status --run-id first
```

The demo uses synthetic renewal records. Look at the validation metric, baseline
and decision in the output. The workspace keeps the snapshot, trained model and
run records together. A candidate that beats its baseline still needs a business
review before anyone uses it to change a decision.

- [Run a classifier with your own configuration](docs/binary-demo.md)
- [Backtest a forecast against a seasonal baseline](docs/forecasting-demo.md)
- [Explore the model and policy examples](models/)
- [Call the framework from Python](examples/binary_demo.py)

For maintainers, the [engine architecture review](docs/engine-review.md) covers use cases,
quality, measured limits and a staged refactor across the five distributions.

## Package ownership

| Package | Responsibility |
| --- | --- |
| ml-contracts | Versioned inputs, outputs and validation |
| ml-framework | Algorithms, preprocessing, fitting and evaluation |
| ml-adapters | Storage and model artifacts |
| ml-http | HTTP transport |
| ml-delivery | Commands, jobs, scoring and release management |

Keep application-specific decisions in the consuming repository. The framework
operates on local files and databases. Budget for one modeling job at a time.

## Verify and distribute

```sh
uv run --locked python -m pytest -q -m 'not network'
uv run --locked python scripts/export_schemas.py --check
uv build --all-packages --wheel --no-build-isolation
```

The build creates five wheels under `dist/`. Install them together in a Python
3.12 environment. This repository is the source for all five packages. GTM
Toolkit imports a reviewed commit with its own `scripts/ml_release.py` and checks
the pinned source offline. See [NOTICE](NOTICE) for the extraction point.

## Upgrading a workspace

Stop all workers sharing a control database before changing their environment.
Keep a copy of the workspace and the previous environment. A draft can still train
and report a comparison. It cannot activate, serve or become a rollback target.
An old receipt remains readable. If an old draft is active, suspend scoring and
restore a verified predecessor or use a clean workspace with an eligible version.

For a local exercise, follow the [draft reproduction](docs/activation-reproduction.md)
through training. To inspect the reference from that completed run, use the same
workspace and contract paths.

```sh
.venv/bin/ml-delivery --workspace "$ws" freeze-reference \
  --model "$model" --policy "$policy" --run-id candidate
```

Inspect the printed development contract and the reference before saving it
under a new filename. Train it with a new run ID and use that contract for
activation. This local workflow does not approve a production deployment.

Run `uv sync --locked` and `.venv/bin/python scripts/verify_install.py` to verify
direct and source-archive builds. The report under `work/` records wheel hashes,
package inventories, import time and peak memory on the current machine.

## Review a decision

- [Manage engine milestones, dependencies and release decisions](docs/roadmap/README.md)
- [Follow the rollout plan](docs/evidence-roadmap.md)
- [Reconstruct historical features](docs/history.md)
- [Interpret repeated accounts and uncertainty](docs/entity-evidence.md)
- [Compare a business rule at fixed capacity](docs/business-baseline.md)
- [Require a reserved tabular comparison for active contracts](docs/holdout.md)
- [Check score drift and mature outcomes](docs/monitoring.md)
- [Read the 0.1.1 upgrade notes](docs/release-0.1.1.md)

- [Inspect CSV data and export classification scores](docs/import-and-export.md)
- [Evaluate a frozen panel](docs/comparison.md)
- [Read the evidence and compare results](docs/review-workflow.md)
- [Backtest electricity demand](docs/demand-pilot.md)
- [Simulate delivery and recovery](docs/staging-rehearsal.md)
