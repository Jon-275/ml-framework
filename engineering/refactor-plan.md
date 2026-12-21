# ML Framework refactor plan

**Decision proposed** · Reviewed against [9e22694](https://github.com/Jon-275/ml-framework/commit/9e226945b0ba77cd42dccafcd37dec6be5422473) · No production release implied

## The problem worth solving

A data scientist can train a promising model in a notebook. Before another team relies on its predictions, someone must explain what decision it supports, which data was available, how it performed against the current method, what was actually delivered and how to undo a bad release. Teams often rebuild those steps for each model.

**Start with one decision that a second person can reproduce and challenge.** A model owner should be able to hand an operator a small, versioned package. An independent reviewer should be able to trace a prediction to its source, verify the comparison and explain what still prevents use. A business owner should be able to read the answer in a minute.

Keep the two repositories. ML Framework owns reusable execution and delivery tools. GTM Toolkit owns sales definitions, account features, business thresholds, policies and actions. A future finance application should be able to use the same framework without importing any GTM code.

### The first investment

1. Close the gap between validation and activation. Protect the active version before adding capability.
2. Make it easy to bring a new dataset and compare a model with the current method. Prove that a second person can repeat the exercise from installed packages.
3. Connect one decision to the input, evaluation, delivered output, approval and observed outcome. Only then add portfolio scheduling and managed environments.

Defer adding algorithms until a pilot exposes a decision the current four tasks cannot handle. The biggest opportunity is to reduce the work involved in making a second model trustworthy.

### What success looks like

| User | Task | Acceptance test |
| --- | --- | --- |
| Analyst | Turn a dataset into a first comparison | Starting from an installed environment, complete a guided synthetic example in 15 minutes without editing library code. Measure with a new user. |
| Model owner | Package a second model | Change only the model package, data mapping and policy. Reuse the runner, evidence, reports and release checks. |
| Data owner | Verify that a prediction used only information available at the time | Trace every required feature to an as-of source. A later correction or delayed label cannot improve a historical replay. |
| Reviewer | Decide whether to approve a candidate | Reproduce the comparison from saved evidence and identify a deliberately missing approval or failed segment without opening a notebook. |
| Operator | Restore the previous working version | Rehearse rollback, score a known batch and verify output identity within the recovery time approved for that use. |
| Business owner | Decide whether to change a process | See the expected benefit, uncertainty, affected population and next action. Track realized outcomes separately from model accuracy. |

These are proposed tests. No adoption or financial result has been measured.

## Reading guide

- [Evidence and the first defect](#what-the-review-established)
- [Package responsibilities and model contracts](#target-design)
- [Proposed user workflow](#how-the-workflow-should-feel)
- [Release controls](#keep-the-evidence-separate)
- [Two reference applications](#two-reference-applications)
- [Twelve recommendations](#delivery-sequence)
- [Implementation milestones, local checks and council design decisions](implementation-plan.md)
- [Upgrade, rollback and expansion criteria](#guardrails-for-the-next-release)

## What the review established

The earlier framework and delivery folders each contain a summary, a saved project README and a reconstruction note. They contain no original Python implementation, executable plugin collection, authenticated receipts or complete schema set. Use the saved READMEs as design evidence and the notes to interpret intent. Reimplement the useful behavior with original code, names and synthetic fixtures. Leave private model names, data, identity mappings, infrastructure IDs and company-specific rules out of this project.

The earlier framework described an unpublished package candidate. The delivery material recorded 18 model packages in 15 scheduling families with **zero production runtime descriptors**. It described how to prepare and assess candidates. It did not demonstrate deployment of those models. The earlier version labels, review counts and concurrency limits do not define requirements for this repository.

The current repository has five Python 3.12 distributions. Its catalog contains 16 algorithm IDs across four tasks. Some algorithms support several tasks and some are available only through Python. The [standalone workflow](../.github/workflows/verify.yml) builds the packages and runs tests. The local offline run passed 725 tests. The code already handles much of training, scheduling and replay.

### First finding to fix

I validated the supplied synthetic renewal contract, trained it and asked the local registry to activate it. Validation reported that the lifecycle prohibited activation and that the frozen baseline reference was missing. The same contract produced an eligible comparison and became active at generation 1.

[ModelContract.activation_gaps](../packages/ml_contracts/src/ml_contracts/model.py#L113) lists both conditions. [The release verifier](../packages/ml_delivery/src/ml_delivery/releases.py#L61) rejects a paused model but permits the draft in this example. A run can generate a baseline for comparison even though the contract does not identify an approved frozen baseline. This is a local consistency defect. The probe used synthetic data and made no external change.

**Fix this before expanding the model catalog.** Keep research runs available. Apply one activation rule to the CLI, Python API, scheduler and retry paths. If a tutorial needs an active model, supply a separate complete demo contract, a verified baseline and an isolated demo workspace. No example should teach users to bypass the rule.

[Reproduce the finding and verify the fix](activation-reproduction.md)

### Which ideas to keep

| Capability | What exists today | Decision |
| --- | --- | --- |
| Model configuration | [ModelContract](../packages/ml_contracts/src/ml_contracts/model.py), [DatasetSpec](../packages/ml_contracts/src/ml_contracts/data.py), typed algorithms, prohibited uses, feature availability, policy and baseline references | Extend by reference. Add a separate decision contract so changing an owner does not invalidate a trained model. |
| Model execution | [Classification](../packages/ml_delivery/src/ml_delivery/runner.py), [regression and clustering](../packages/ml_delivery/src/ml_delivery/tabular_runner.py), [forecasting](../packages/ml_delivery/src/ml_delivery/forecast_runner.py) | Share run preparation, identity, persistence and failure handling. Preserve each task's split, metrics, outputs and evidence. |
| Quality | [Promotion policy](../packages/ml_contracts/src/ml_contracts/promotion.py) and [paired comparisons](../packages/ml_framework/src/ml_framework/promotion_evidence.py) | Retain baseline checks. Add explicit business limits, evidence freshness, sample sufficiency by independent unit and protected final evaluation. |
| Data and outputs | [Snapshots](../packages/ml_adapters/src/ml_adapters/snapshots.py) and [transactional output store](../packages/ml_adapters/src/ml_adapters/duckdb_store.py#L188) | Keep the local implementation. Add independent readback receipts and a controlled retry test for each external destination. |
| Operations | [Run journal](../packages/ml_adapters/src/ml_adapters/control.py), [scheduler](../packages/ml_delivery/src/ml_delivery/scheduling.py), [registry](../packages/ml_adapters/src/ml_adapters/registry.py), [pinned scoring](../packages/ml_delivery/src/ml_delivery/serving.py) | Preserve locks, leases, generation checks and recovery. Separate portfolio planning, execution, approval and verified deployment. |
| Extensibility | [Algorithm catalog](../packages/ml_framework/src/ml_framework/algorithm_catalog.py) and installed job entry points | Separate inspection of model metadata from importing executable code. Expose a supported capability matrix for each runner. |
| Software release | Locked dependencies, typed packages and wheel builds. GTM consumes a pinned source snapshot. | Verify clean installed wheels and publish immutable release evidence before offering a distribution channel. A checksum alone cannot establish who approved a release. |
| Portfolio and reporting | Local status and per-run evidence | Add a read-only plan, a decision brief and dated portfolio changes. Build publication adapters only after a team uses the drafts. |

## Target design

Use the existing distributions. Keep both the modeling library and the delivery workflow in this repository. Give the business team one package per decision in its own application repository. Let several models contribute to that decision.

```mermaid
flowchart TB
    A["Application-owned decision package<br/>owner, outcome, models, data mappings, policy"] --> B["Validate and plan<br/>no model import or external writes"]
    B --> C["Freeze inputs and train"]
    C --> D["Compare on the same historical cases"]
    D --> E["Score to staging and verify saved outputs"]
    E --> F["Build candidate evidence"]
    F --> G{"Independent review<br/>for this intended use"}
    G -->|Changes needed| H["Keep current version and record the blocker"]
    G -->|Approved| I["Authorized deployment and readback"]
    I --> J["Monitor outcomes and rehearse rollback"]
    J -->|New evidence| B
    F --> K["Decision brief and portfolio update"]
    J --> K
```

Staging is isolated from operational destinations. The reviewer can reject a candidate at any point. Training and reporting never grant authority to deploy or change a business record.

### Responsibilities and code changes

| Distribution | Refactor | Keep outside |
| --- | --- | --- |
| `ml_contracts` | Add small versioned types for decision, output, execution plan, run evidence, candidate, approval and deployment receipt. Share canonical serialization, schema exports and migrations. | Database connections, estimators and mutable approval flags |
| `ml_framework` | Split the 2,113-line catalog into definitions, registration, estimator construction and tuning. Keep one registry and the existing public imports. Extract task-specific evaluation behind typed interfaces. | CRM stages, SQL for a particular customer, portfolio scheduling |
| `ml_adapters` | Implement snapshot, artifact, output, journal and receipt interfaces. Keep DuckDB, SQLite and Parquet as the reference implementation. Add optional destinations one at a time. | Approval policy and model-specific thresholds |
| `ml_delivery` | Keep the CLI thin. Extract the common run service first. Split the 1,849-line scheduler into planning, lease management, dispatch, recovery and notification behind its existing API. Separate candidate review from activation. | Application feature logic and implicit production credentials |
| `ml_http` | Retain the common transport. Make integrations own retry eligibility and reconciliation of uncertain writes. | Vendor SDKs, workflow approvals and business logic |

The line counts identify review areas at the inspected commit. They are not success metrics. Make one behavior-preserving extraction per pull request, with characterization tests first. Keep the current dependency direction. A consumer may install a plugin, but the framework cannot import a consumer.

### Keep the GTM integration narrow

The [GTM model package](https://github.com/Jon-275/gtm-toolkit/blob/30ad92d1576429a12b5f9906544cc3a6cf353244/packages/gtm_models/pyproject.toml) depends on the ML delivery package and both tabular and forecast extras. Separating Git repositories has not reduced the default installation footprint. Measure distribution count, download size, cold start and peak memory for a file review, one classification run and a forecast. Use those measurements before splitting more packages.

- Keep validation, feature contracts and evaluation math in the framework. Keep the choice of business population, thresholds and actions in GTM. Test a common set of input scores against both evaluation paths.
- Isolate public-data demonstration readers from production service interfaces. GTM benchmark modules currently import data preparation code from `ml_delivery`. Give benchmark consumers a documented import path before moving these readers into an optional examples profile.
- GTM's application registry and the framework's local registry can both record model state. Map their responsibilities before migrating storage. Identify one authority per deployed model and target. Store an immutable reference in the other registry. Never let two independent pointers compete for the same decision.
- Keep `sla-check` and `outbox-drain` as consumer-owned scheduled jobs. Check discovery with and without the consumer installed. Planning must not invoke a job or import a proposed plugin.
- Test a contracts-only installation without estimators. Then test tabular, forecasting and full GTM profiles in clean environments. Keep compatible releases within the current `>=0.1,<0.2` consumer range. A new minor series needs a deliberate compatibility change in all affected manifests and both locks.

### The model package a team should maintain

Use the existing strict JSON format first. Offer YAML only through a single parser into the same schema if users need it. A directory represents one decision and references independently versioned model components.

```text
decisions/renewal-review/
  decision.json             purpose, users, owner references, outcome and restrictions
  models/renewal.json       existing task, feature schema, split and algorithm configuration
  policies/renewal.json     frozen comparator, metric, minimum gain and required groups
  output.json               key, units, destination alias, write and readback rules
  operations.json           review window, alert owner, recovery target and rollback evidence
  tests/                    known inputs, expected decisions and refusal cases
```

Keep raw records, credentials, model binaries, logs and signed approvals outside the package. A draft can contain missing owners or thresholds. It must say what is missing and cannot qualify for operational use.

| Record | Required information | What invalidates it |
| --- | --- | --- |
| Decision | Intended and prohibited uses, owner roles, decision time, population, outcome and horizon | Change to application, population or intended use |
| Model | Grain, entity key, target, label maturity, feature availability, source lineage, algorithm and parameters | Changed input meaning, code or model bytes |
| Evaluation | Frozen reference, comparison cohort, metric direction, decision threshold, uncertainty, exclusions and required groups | Mismatched cohort, reused audit set, immature outcomes or missing groups |
| Output | Stable row key, measure, unit, currency where relevant, as-of time, destination and retry rule | Duplicate keys, changed values, count difference or unverifiable readback |
| Operations | Confirmed model, data, business and operations owners, independent reviewer, review interval, maximum restoration time and last verified fallback | Expired evidence, changed owner authorization, missing rehearsal or failed recovery |
| Candidate | Exact package, model, data, environment, policy and evidence digests together with target environment | Any identity mismatch, superseded decision or expired approval |

Store decisions and approvals separately. A change in ownership should trigger a new authorization check without silently rewriting historical approvals or forcing an unnecessary model fit.

## How the workflow should feel

**Proposed interface.** Keep `ml-contracts` and `ml-delivery`. Add a guided route to the existing commands. These examples describe the target experience, not commands available today.

```sh
ml-delivery --workspace work/renewals init --example renewal-review
ml-delivery --workspace work/renewals inspect-data --input renewals.csv --mapping fields.json
ml-delivery --workspace work/renewals plan --decision decisions/renewal-review
ml-delivery --workspace work/renewals evaluate --plan plan.json
ml-delivery --workspace work/renewals inspect --candidate candidate.json
ml-delivery --workspace work/renewals report --candidate candidate.json --format markdown
```

1. **Start.** Create a draft in a new directory. Never overwrite a model, enroll it in a schedule or grant approval. Show a small example input and expected output.
2. **Plan.** Validate configuration without opening a remote connection or importing model code. Show the decision, allowed data, row key, comparison, estimated work, destinations, missing permissions and unresolved requirements. No external writes.
3. **Evaluate.** Execute the frozen plan in an explicitly selected environment. If input identity changes, refuse reuse and explain what changed. Show progress and where a failed run can safely resume.
4. **Inspect.** Explain why the candidate won, lost or could not be judged. Let the reader trace a figure down to the recorded cohort, exclusions, baseline and calculation.
5. **Report.** Give the owner a short brief, with technical evidence available separately. Approvals and deployment happen through separate authorized actions.

### Bring your own data

The current preparation commands focus on demos and named public datasets. The [snapshot service](../packages/ml_adapters/src/ml_adapters/snapshots.py#L188) already normalizes records, checks a time cutoff and rejects an existing snapshot ID bound to different data. Expose that service in a general file workflow instead of writing a second ingestion engine.

1. Start with a local CSV and a versioned field map. Identify the business key, observation time, when each input became available, outcome maturity, types, units and timezone. Preserve identifiers with leading zeros.
2. Inspect the file read-only. Explain errors using column, row number and a corrective action. Hide sensitive values. Report counts for input rows, valid rows, rejected rows and unique keys. Reconcile independent totals supplied by the owner before freezing any input.
3. Freeze a validated snapshot only on an explicit request. A historical correction gets a new identity. Keep a reproducible record of field mapping, source version, transformation revision and decision cutoff.
4. Export a scored file, row-level reason codes, a small run manifest and a human-readable comparison. Include entity, observation time, horizon, model version, units and run ID. Compare the exported key set and counts to eligible input rows. Require an explicit destination and refuse accidental overwrites.

**Acceptance fixture.** Supply ten records with one duplicate key and one different row carrying a feature first available after the decision date. Show both failures. Refuse to train on the eight remaining rows by default. Correct the two records, confirm ten distinct eligible keys and verify that a reordered replay preserves the logical digest. Changing a value under the old snapshot ID must fail. This tiny fixture tests data handling only.

### Example decision brief

> **Should we use the new renewal scores to prioritize next week's calls?**
>
> **Keep the current list.** The new model ranked renewals better in the test period. We still lack enough mature outcomes for small accounts and have not verified a second delivery to the destination.
>
> **Next steps.** The data owner will confirm when outcomes are complete. The operator will repeat the same batch and check the saved rows. Until both checks pass, the new scores stay in shadow mode.

This is illustrative copy. A generated brief must supply denominators, dates, comparative values, confidence bounds and the source run behind each claim. It should say what changed since the previous accepted report and suppress no failed or unjudged groups.

## Keep the evidence separate

| Question | Authoritative record | Who can change the outcome |
| --- | --- | --- |
| What did we intend? | Immutable plan, selected configuration and data bindings | Model and data owners submit a new revision |
| Did the job finish? | Attempt journal and stored result | Runner or read-only reconciliation with the execution system |
| Were the right rows delivered? | Destination readback with stable keys, row count and digest | Destination adapter supplies independently read evidence |
| Did the model earn consideration? | Recomputed comparison and required group results | Evaluator applying the frozen policy |
| May this version be used here? | Current, independently verified approval for the exact candidate and intended environment | Authorized reviewers, including one independent of the model owner |
| What is actually serving? | Environment readback, artifact digest and active generation | Deployment controller with rollback authority |
| Did changing the process help? | Mature outcomes and a credible comparison of the old and new business policies | Business owner with the analytics team |

A plan is always non-executing. An execution can succeed while quality fails. A passing model can remain unapproved. An approved deployment can fail to install. A verified deployment can deliver poor business results. Represent each fact independently and calculate the recommendation from the records.

### Identities and failure rules

- **Logical run and attempt.** Fix the plan, code, runtime and input identities under a logical run ID. Retries get new attempt IDs. Return an existing verified result for an identical completed request. Reject a changed binding under the same run ID.
- **Data lineage.** Compare candidates on the same frozen panel, split and evaluation cutoff. A training snapshot may differ from a scoring or later backtest snapshot. Record the stage, governed source lineage, event time, availability time and outcome maturity for each. Reconcile the lineage rather than requiring identical row counts across different stages.
- **Delivery.** Stage a batch under a stable key. Read back every committed row from the destination. Compare counts, distinct keys and a digest over a canonical ordering with explicit null, decimal and timestamp rules. During destination certification, repeat the same logical batch as a distinct attempt and verify identical persisted output with zero duplicate keys. A replay that only returns a cached result does not exercise the destination.
- **Uncertain outcome.** Record an intent before a remote submission. If an acknowledgement is lost, look up the remote job or batch by its idempotency key. If the outcome is unknowable, stop and request reconciliation. Never guess that nothing happened.
- **Provenance.** Record the application revision, exact ML release, built distribution hashes, resolved environment, feature contract, stage snapshots, split, model bytes, policy, output and assessment. Verify against independent expected values. Today's [runtime fingerprint](../packages/ml_delivery/src/ml_delivery/runner.py#L143) covers selected versions and four package source trees. It does not establish the approved Git revision or integrity of every installed dependency.
- **Approval.** Bind each approval to a candidate digest, environment, intended use and validity window. Preserve revocation and supersession. Unconfirmed ownership, missing evidence and stale facts block use. Neither a local flag nor a successful build can supply an independent identity.
- **Recovery.** Check the expected active generation and lease before switching versions. Keep batches pinned through a concurrent update. Verify a known-good predecessor and the destination after rollback. If no predecessor exists, disable that decision and restore the documented manual process.
- **Privacy.** Keep raw logs, SQL text, secrets and infrastructure identifiers outside review bundles. Build summaries from allowed fields and test exports with planted sensitive strings. Record retention responsibility. Never delete uncertain or unreconciled evidence automatically.

## Two reference applications

### 1. GTM Toolkit, renewal review

Start with the current synthetic renewal example for installation and the regression test. Build a separate, time-ordered fixture for the business trial. Each observation represents one contract renewal known at a decision date. Preserve the customer ID so repeated contracts can be grouped during evaluation.

**Decision.** A customer success manager has a fixed number of calls. Which renewals should the manager review this week, and where is the evidence too weak to use a score?

- Compare against the team's frozen prioritization rule and its existing model, if any. Measure the share of eventual losses found within the available call capacity in an offline comparison. Keep every qualifying customer on the operational Monday list. Also report precision at that capacity, calibration and coverage by segment.
- Use outcomes that have had time to mature. Exclude information posted after the decision date. Hold back the most recent complete cohort for the final comparison.
- Add a second model only if it changes the decision. For example, estimate loss given nonrenewal. Multiply a calibrated probability of nonrenewal by expected loss **conditional on nonrenewal** for the same currency and horizon. A 20% probability times a conditional loss of $50,000 gives $10,000 in expected exposure. If the amount is already unconditional, multiplying again understates exposure.
- The application decides which accounts qualify for action. Exposure cannot establish how much a call would save. Measure the value of outreach with a controlled comparison, including effort and cost, before claiming benefit.

### 2. Operations, hourly electricity demand

Use a small synthetic panel first, then the public meter example with verified source attribution. Predict hourly demand by meter for the next 24 hours. Freeze the cutoff, compare with a seasonal reference at multiple historical origins and use identical timestamps for both models.

Report scaled error by meter and absolute error in the declared power unit. Preserve the distinction between average power and energy over an interval. Report exclusions such as a zero baseline scale. A large number of hourly observations cannot substitute for enough independent series. The [current bootstrap](../packages/ml_framework/src/ml_framework/promotion_evidence.py#L194) resamples series while counting forecast rows as events. Add separate requirements for rows, independent units and history. Block a confident promotion claim from one series repeated over many timestamps.

This example must work from the installed ML distributions without GTM. Reuse the same plan, evidence, report and rollback path. A future cash collections pilot should wait until a Finance owner supplies agreed invoice grain, payment timing, partial payment, currency and write-off definitions.

## Delivery sequence

The numbers identify design recommendations. The [implementation plan](implementation-plan.md) groups them into local tasks and GitHub milestones. The [task register](implementation-backlog.csv) lists dependencies, estimates and acceptance tests. Teams can prototype in parallel. Integrate upstream changes first and update the GTM pin separately with a compatibility report.

| Order | Owner and dependency | Deliverable | Exit test |
| --- | --- | --- | --- |
| 01 | ML lead, first | Capture current CLI, public import, schema, artifact and run behavior. Add a failing test for the draft activation finding. | Run the [reproduction](activation-reproduction.md). Confirm today’s contradiction before changing code. Save fixtures from the current release for later upgrade tests. |
| 02 | ML lead and operator, after 01 | One activation policy shared by manual, API and scheduled calls. Separate demo and eligible fixtures. | Draft, paused, missing, mismatched and stale inputs never advance the active generation. An eligible run activates once. A retry leaves the generation unchanged. |
| 03 | Release engineer, after 01 | Exercise built wheels outside the source tree, including a negative contract test, import origin, distribution inventory and two entry points. Record exact dependency profiles. | Clean installs pass under Python 3.12 on supported runners. Wrong wheel, stale lock or accidental GTM import fails. Rebuilding does not silently overwrite evidence. |
| 04 | Product and data owners, after 01 | Versioned decision, model reference, output and operations contracts. Create-only starter package, file inspection, validated snapshot creation and static planning. | Valid draft reports missing fields. Unknown keys, duplicate models, illegal feature timing and ambiguous outputs fail. No network, plugin execution or destination writes during planning. |
| 05 | Runtime engineer, after 02–04 | Extract common run preparation, journal and recovery. Keep task logic separate. Preserve old entry points. | Old and new implementations produce equivalent predictions, policy decisions and rejection reasons on frozen fixtures. Explain any digest migration and retain old readers. |
| 06 | ML evaluation lead, after 04–05 | Shared comparison report with temporal, entity and group checks, uncertainty, baseline lineage and sealed final audit data. | Leakage, an insufficient group, an undefined metric, changed cohort, repeated test-set tuning and unsupported metrics cannot produce a pass. Preserve diagnostic-only clustering. |
| 07 | Integration engineer, after 04–05 | Local output adapter, canonical persisted-row digest, independent readback, retries and reconciliation. | Exercise duplicate keys, a changed value at identical count, partial failure, a lost acknowledgement, a second real write and simultaneous attempts. Show one correct final batch. |
| 08 | Release and operations leads, after 03, 06 and 07 | Immutable candidate assembled from validated stage evidence. Add independent review and deployment verification interfaces and recovery drills. | An altered package, expired approval, wrong target, missing role or failed rollback blocks use. A successful simulated deployment is labelled simulated. |
| 09 | Product lead, after 06–08 | Read-only decision brief, detailed appendix, prior-period changes and portfolio status. | A reviewer can trace a result to its source and identify every unresolved blocker. Repeated rendering from the same evidence is deterministic. |
| 10 | GTM and operations owners, after 09 | Run the two pilots above. Update the GTM dependency pin and exercise the installed application. | Neither pilot changes shared code for business rules. The GTM smoke tests, observed outcomes review and a timed recovery exercise pass. Record adoption evidence before broader rollout. |
| 11 | Platform lead, after 10 | Static model descriptors, dependency graph, compatible family plans, scheduler decomposition and bounded concurrency experiments. | Reject duplicate registrations, cycles, incompatible input cutoffs, unavailable runners and concurrent writes to the same destination. Preserve lease fencing and a single-worker default. |
| 12 | Product owner, demand dependent | Add one managed runtime or data warehouse adapter and one reporting adapter where a pilot justifies them. | Prove offline planning, read-only inventory, credential isolation, submit and reconcile, status readback and controlled recovery in a nonproduction environment. |

**First two milestones.** Deliver 01–03 together in M1 and promptly update GTM in G1. Start 04 locally after 01 and deliver it in M2. The combined demonstration should show a rejected draft, corrected input, a comparison and a clear list of outstanding requirements. Full candidate review follows in 08. A model that only ranks well cannot change a business process on its own.

## Guardrails for the next release

### Changes that deserve their own design

| Request | When to take it on | Minimum proof |
| --- | --- | --- |
| Ranking | A user chooses a small number of items from a defined group | Group-aware splits, a documented candidate set, comparison at the actual selection limit and a check for exposure bias |
| Anomaly detection | An operator can describe a costly exception and an alert budget | Backtest at the available review capacity and measure false alarms, missed events and detection delay |
| Uplift | A team records treatments and can defend how subjects were assigned | Predefined treatment, outcome window, overlap checks and a credible policy evaluation. A propensity score alone cannot establish intervention benefit. |
| Automated selection and tuning | Manual comparisons repeatedly consume analyst time | Bounded compute, common folds, logged search history, winner selected without consulting the final holdout and a fresh comparison against the incumbent |
| Explainability | A user can identify a decision that an explanation changes | Stable feature mapping, correct preprocessing, reference population and clear distinction between association and causality |
| Concurrent model families | Measured waiting time is limiting delivery | Demonstrate comparable snapshots, memory limits, isolation, cancellation and recovery. Make limits configurable. |
| Managed execution and offline installation | A consumer requires a managed environment or an offline deployment | Allowlisted artifact contents, approved wheel set, independent integrity checks before model imports, bounded retries and verified status records |
| Publication and enterprise integrations | Reviewers already use the local evidence and need a particular destination | Preview first, allowlisted fields, explicit authorization, readback and a receipt tied to exactly what was published |

Avoid a generic workflow engine, a new database service or a third repository during the pilot. Avoid copying a historic vendor-specific approval chain or guessing at missing schemas. Keep integration points replaceable. Revisit the package count only when an actual consumer has a dependency or release problem.

### Upgrade and cutover

1. Capture a small set of old contracts, CLI outputs, run receipts, active pointers and rollback records. Record current runtime and artifact bindings. Rehearse the migration in a disposable copy of a workspace.
2. Version new evidence separately. Preserve original bytes and digests for historical records. Older evidence remains readable. If the new policy requires facts that never existed, report the missing facts and require a new evaluation.
3. Keep package, schema, model, policy and deployment versions distinct. A refactor can change the runtime fingerprint even when predictions are identical. Recheck compatibility explicitly. Never rewrite an old release receipt to make it look current.
4. Test the supported Python and operating system combinations on clean runners. Verify both wheels and wheels built from source archives, installed import paths, public types, dependency locks and missing optional dependencies. Generate a software component inventory and build record per supported profile. Record which evidence is independently authenticated.
5. Run both paths in shadow on frozen inputs, without duplicate operational writes. Compare scores within agreed tolerances, decisions exactly, and persisted keys and amounts exactly. Investigate every unexplained difference. Test a changed package, a failed final swap and restoration of the old pin.
6. Upgrade the GTM source lock only after the upstream commit passes its checks. Compare the exact package trees, exercise the two scheduled GTM jobs, run the documented walkthrough and verify one batch with the candidate runtime. A dependency upgrade cannot authorize a model or change an active business policy.
7. Retain the old environment, model and evidence until the pilot owner accepts a rollback rehearsal. Record who can suspend the new process, how recovery is verified and when the previous version may be retired.

### Evidence for deciding whether to expand

Measure onboarding time, manual handoffs, time to reproduce a result, failed or ambiguous writes, late or missing labels, assessment coverage by group, approval lead time and actual recovery time. Establish baselines on the first pilot before setting improvement targets. Track model performance by forecast horizon and decision cohort. Keep observed business results separate from any estimate of incremental impact.

**Proceed** when a second team runs the documented workflow without changes to shared code, a reviewer reproduces the comparison, a failed update restores the prior state and both pilots have named owners for live outcomes. **Hold** if a critical figure cannot be reproduced, any active version lacks authority for its use, or retries can change an outcome silently.

## Evidence map for maintainers

| Material reviewed | Design implications | Limits |
| --- | --- | --- |
| Earlier framework summary, reconstruction note and saved framework README, especially lines 1–57 and 140–202 | Typed tasks, optional runtime adapters, package integrity, separate job status, external evidence and closed-period replay | The source, original receipt implementation and completed release evidence were unavailable. |
| Earlier delivery summary, reconstruction note and saved delivery README, especially lines 34–130, 228–457 and 458–576 | Decision contracts, exclusions, registered families, static inspection, independent review, exact-run reconciliation, controlled retries and business reports | The material documents a design and an inventory. It does not certify live production use. |
| Current [model examples](../models/), [automation tests](../tests/test_automation.py), [forecast release tests](../tests/test_forecast_releases.py) and [workflow tests](../tests/test_run_workflow.py) | Preserve working behavior through characterization tests. Extend the checks for authority, evidence and operational recovery. | Synthetic and offline exercises cannot establish customer impact. |
| Current [GTM consumer](https://github.com/Jon-275/gtm-toolkit/pull/428) | Separate ownership, pin a reviewed release and keep one-step installation | A source pin is a dependency control. Model readiness and deployment require their own evidence. |
