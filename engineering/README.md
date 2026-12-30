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
| Model-free report verification and rendering | [ml-reporting](../packages/ml_reporting/src/ml_reporting/) |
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
logs for diagnosis. Use the [published checksums](workflow-sha256.txt)
to check the six wheels and six source archives. Keep the [independent recovery fixture](distribution.json)
unchanged when building the packages. Use [build inspection](../scripts/check_enhancement.py)
to verify package membership, the lock and installed inventories.

## Open-source publication

Get owner approval for the exact revision and its intended use. Run the
checkout checks, verify archive contents and checksums, and run the examples
through both installation paths. Review source history, metadata, build logs
and downloads for credentials, customer data, local paths and private review
material. Document known limitations and [dependency advisories](../SECURITY.md#dependency-advisories).
Verify the public download and installation after publication.

## Enterprise qualification

Before recommending a deployment, require matched resource measurements,
both installation paths, working examples, independent restore, downstream
checks and observed host evidence. Public availability alone establishes
none of these for a particular deployment.

For client checks, use the [read-only inventory](../scripts/check_workflow_hosts.py)
before preparing an isolated project. The [trace checker](../scripts/check_workflow_traces.py)
requires separate operator and reviewer identities, pinned manifest bytes and
redacted observations for both invocation routes. Independent review must
confirm actual calls, effects, identities, values and limitations. File presence
or a simulated exchange cannot establish support.

Use [the gate inventory](../scripts/check_workflow_release.py) to reconcile
reviewer approvals with the exact candidate. Each required entry binds a
revision, reviewer, result and evidence digest. Store the evidence under its
digest in the private review folder and supply the separately approved digest
of the JSON inventory. Missing evidence, a failed check or a changed revision
keeps the recommendation on hold. A complete inventory confers no authority
to distribute software.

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

### Check a workflow change

Use the table below to review a change to the evidence boundary. The owner
names describe responsibilities. The release check in the last column
must hold before exposing the capability to callers. This table does
not certify availability in an installed version.

| Owner or mode | Responsibility | Required check |
|---|---|---|
| BaseRun | Coordinate authorized stages | One request binds one immutable input and at most one current writer |
| ModelIO | Open inputs and publish outputs | Refuse links, stale inputs and unowned files |
| Model | Learn and predict with a fitted bundle | Reload with the same feature order and reproduce the scores |
| ModelReport | Render a verified projection | Deny training imports, raw labels and unpublished cells |
| fit_and_evaluate | Fit on training data | Hold validation and reserved outcomes out of preprocessing |
| score | Apply an identified model | Verify the artifact and input mapping before prediction |
| compare | Assess matched predictions | Refuse a missing key or inconsistent unit before computing gain |
| monitor | Compare fixed windows | Keep drift separate from quality until outcomes mature |

| Capability | Owner | Required check |
|---|---|---|
| C01 | Delivery settings | Reject duplicate names before normalization |
| C02 | Delivery intake | Assign a disposition to every source ordinal |
| C03 | Framework split | Seal disjoint partitions and count purged rows |
| C04 | Framework preprocessing | Change validation values without changing fitted features |
| C05 | Framework catalog | Resolve aliases by task before loading a provider |
| C06 | Framework evaluation | Match the complete panel and resample independent units |
| C07 | Contract policy | Block decisions with missing evidence or insufficient support |
| C08 | Execution and presentation ledgers | Replay the original receipt and reject changed inputs |
| C09 | Delivery selection | Keep every trial inside development and require a complete search |
| C10 | Framework calibration | Exclude calibration records from fitting and model selection |
| C11 | Framework explanations | Verify the bundle and restrict local contributions |
| C12 | Framework monitoring | Require comparable populations and ordered windows |

| Analyst skill | Entry point | Required check |
|---|---|---|
| S01 | ml-design | Confirm the decision and show settings before saving |
| S02 | ml-check-data | Require separate data access and disclose only approved counts |
| S03 | ml-run | Submit once and recover acceptance by request ID |
| S04 | ml-score | Require the authorized fitted artifact and reconcile keys |
| S05 | ml-analyze | Use verified evidence without fitting a replacement |
| S06 | ml-compare | Require matching keys, targets and cutoffs |
| S07 | ml-report | Reproduce the view without rereading labels |
| S08 | ml-monitor | Separate drift alerts from evidence about outcomes |
| S09 | ml-verify | Withhold success for a missing or altered manifest |
