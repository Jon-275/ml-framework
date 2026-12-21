# Engineering guide

Start with the [renewal example](../README.md#try-a-renewal-model) to see the
data, model and decision together. Use the [user guide](../docs/README.md)
to choose a workflow.

## Repository guide

| To change or inspect | Start here |
| --- | --- |
| Input schemas, model definitions and decision rules | [ml-contracts](../packages/ml_contracts/src/ml_contracts/) |
| Feature preparation, fitting, scoring and statistical comparisons | [ml-framework](../packages/ml_framework/src/ml_framework/) |
| Snapshots, model storage and data access | [ml-adapters](../packages/ml_adapters/src/ml_adapters/) |
| HTTP requests, deadlines, retry limits and authentication | [ml-http](../packages/ml_http/src/ml_http/) |
| Commands, scheduling, approvals and recovery | [ml-delivery](../packages/ml_delivery/src/ml_delivery/) |

Keep the engine independent of command-line options, workspace layout and
external services. The consuming application defines business policy.
For example, [account assignment](../docs/territories.md) uses a synthetic
market and a local receiver. The application supplies seller eligibility,
capacity and approval rules.

## Trace a result

1. Read the [model and policy](../models/synthetic-renewal/). Resolve the
   [estimator and task](estimators.md) together.
2. Follow [the runner](../packages/ml_delivery/src/ml_delivery/runner.py)
   into [training](../packages/ml_framework/src/ml_framework/training.py).
   Check the training and validation populations separately.
3. [Compare the errors](../docs/compare.md). Use [paired observations](inference.md)
   to check how the choice of unit affects the conclusion.
4. For [business decisions](../docs/decisions.md), distinguish a better
   prediction from the [effect of an intervention](experiments.md).

## Verify a checkout

Use Python 3.12, uv and Devloop. Follow the [setup instructions](../docs/install.md)
and run these commands from the repository root.

```sh
uv sync --locked
devloop doctor
devloop verify
```

Expect a healthy environment and passing checks. Review each failure in
the verification output. The test suites cover [contracts](../packages/ml_contracts/tests/),
[HTTP behavior](../packages/ml_http/tests/) and [integration](../tests/).
The [measurement files](../examples/fixtures/measurements/) provide fixed
inputs and expected results for tests. Measure your own workload on the
target machine before setting resource limits.

For the installed examples, set `build` to the absolute path of the directory
containing `inspection.json` from the installation check. Run
`.venv/bin/python -m scripts.check_guides "$build"`. Both the direct wheels
and the packages built from source should pass. Keep a failed build and its
logs for diagnosis. The [distribution manifest](distribution.json) supplies
the file digests used by the [installation test](../tests/test_user_guides.py).

## Work safely

Use a private workspace with one writer. Review providers before installing
them because installation and imports can run code. Load only verified
models created in that workspace. Follow the [data checks](../docs/data.md#use-your-own-data)
and [backup and recovery instructions](../docs/operations.md).

Use trusted absolute paths for external commands. Supply the webhook token
through `ML_DELIVERY_NOTIFY_WEBHOOK_TOKEN`. Keep credentials, customer data
and individual scores out of notifications and logs.

See the [contribution rules](../AGENTS.md) and
[design and writing guidance](../.agents/skills/repo-clarity/SKILL.md).

## Choose the evidence boundary

Start with the record you already have. A run ID, an assessment digest
and a score file identify different things.

| Input and entry point | Owner | Effects and checks |
|---|---|---|
| Model, policy and snapshot for binary training · `run_experiment` | [Delivery runner](../packages/ml_delivery/src/ml_delivery/runner.py) | Takes the model job lock, starts or reopens a run and checks the stored artifacts and predictions. The training diagnostic is average precision. Read the policy metric on the matched validation panel for the decision. |
| Decision directory and finished binary run · `export_scores` | [Intake](../packages/ml_delivery/src/ml_delivery/intake.py) | Checks mapping, policy, snapshot and prediction identities before writing the private batch. Reconcile every partition and verify the manifest. Only the validation partition supports the comparison. |
| Actuals and two sets of predictions · `compare` | [Assessment](../packages/ml_framework/src/ml_framework/assessment.py) | Matches the entire declared panel in memory. Counts independent entities, computes paired losses and returns blockers. Does not train, persist a claim or activate a model. |
| Sealed assessment digest · `audit_brief` | [Audit brief](../packages/ml_delivery/src/ml_delivery/brief.py) | Reads the result and verifies the seal. Use a separate authorized evaluation to consume reserved outcomes. Never rerun an evaluation to fix a missing presentation. |

Run the [renewal example](../docs/data.md) and the
[paired comparison](../examples/compare_predictions.py) in separate
private directories. The [boundary checks](../tests/test_workflow_03.py)
exercise the paired calculation with training and workspace imports denied.
