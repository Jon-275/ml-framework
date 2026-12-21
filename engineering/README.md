# Engineering records

Use the [user guide](../docs/README.md) for current instructions.
This directory preserves implementation history, test fixtures and the
evidence behind [engineering decisions](roadmap/README.md). Historical
instructions and figures describe the checkout at which they were recorded.
Reproduce an experiment at the recorded commit using its matching environment.

The original registers, call inventory and receipts still identify files by
their recorded paths. To locate a record here, replace the leading `docs/`
in a historical path with `engineering/`. Keep the original identifier
when verifying a receipt. Tests check those identifiers independently.

## Repository guide

| Component | Responsibility |
| --- | --- |
| [ml-contracts](../packages/ml_contracts/src/ml_contracts/) | Shared data types, schemas and validation |
| [ml-framework](../packages/ml_framework/src/ml_framework/) | Data preparation, training, forecasts and evaluation |
| [ml-adapters](../packages/ml_adapters/src/ml_adapters/) | Snapshots, storage and model files |
| [ml-http](../packages/ml_http/src/ml_http/) | Requests, retries and timeouts |
| [ml-delivery](../packages/ml_delivery/src/ml_delivery/) | Commands, jobs, scoring and activation |

Keep business rules in the consuming application. See [examples](../examples/)
and [configurations](../models/). Check [contracts](../packages/ml_contracts/tests/),
[HTTP behavior](../packages/ml_http/tests/) and [integration tests](../tests/).
Follow [AGENTS.md](../AGENTS.md) and the
[writing and design rules](../.agents/skills/repo-clarity/SKILL.md).

## Verify a checkout

From the repository root, run `uv sync --locked`, `devloop doctor` and
`devloop verify`. To test the installed walkthroughs, use the directory
containing the `inspection.json` from that build. Set `build` to its absolute
path and run `.venv/bin/python -m scripts.check_guides "$build"`.
Expect both direct and rebuilt installations to pass. Preserve a failed
build and its logs for diagnosis. Keep the verification workspace private.
