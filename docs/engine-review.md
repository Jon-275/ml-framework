# ML Framework as a shared decision engine

**Recommendation** · Keep the five distributions. Organize them around a small Python API for evidence, a training API for each model family and a separate set of services for durable execution. Make it possible to bring predictions from a spreadsheet, a statistical model, an external service or the built-in trainers and answer the same question. Did the candidate outperform the agreed reference on the same observations, under the declared constraints, with enough independent evidence to justify further review?

The strongest current use is reproducible, single-machine batch work with a trusted operator. The release can train, compare and rehearse recovery. A new consumer can now use the comparison engine alone on the development branch. A multi-tenant service, a financial ledger and a causal inference platform would each require additional controls and evidence.

This review covers [v0.1.1](https://github.com/Jon-275/ml-framework/tree/fee19d223fb6ba4a221c11e1209e9383f36b46e6), the local implementation at `c6fbffa`, and a disposable integration with GTM Toolkit `1f04451d`. It updates the [earlier architecture proposal](refactor-plan.md). The [evidence roadmap](evidence-roadmap.md) remains the plan for field validation. [Measurements and reproduction](engine-evidence.md) distinguish observed behavior from design recommendations.

## How to use it

| Starting point | Entry point | What the result can establish |
| --- | --- | --- |
| A file and a prediction question | [Inspect, freeze and profile](profile.md) before fitting | Schema, time, control totals and training-only summaries on the submitted input. A source owner must attest to completeness. |
| Two methods have already produced scores | [Repeatable comparison](comparison.md) with `ml_framework.assessment.compare` in the development build | Error difference, uncertainty over entities, support and blockers. Works without training or workspace writes. |
| A model needs fitting | [Classifier](binary-demo.md), [tabular runner](../packages/ml_delivery/src/ml_delivery/tabular_runner.py), [forecast](forecasting-demo.md) | A bound run, fitted artifact and task-specific evidence. Clustering returns diagnostics with automatic selection disabled. |
| A method needs independent review | [Freeze a plan, evaluate and inspect](comparison.md) in delivery | A single-use matched comparison in a trusted workspace. Separately, [guarded tabular activation](holdout.md) checks the reserved split after validation. |
| A business rule already ranks cases | [Freeze both rankings](business-baseline.md) before opening labels | Hits at the same capacity, precision and share of all losses found. Customer actions stay in the application. |
| Scores have been used over time | [Monitor](monitoring.md) and [rehearse recovery](staging-rehearsal.md) | Score distribution changes, matched, missing and immature labels, calibration diagnostics and a simulated restoration. |

Run the following in the development checkout. Use a new workspace for each exercise.

```sh
uv sync --locked
uv run --locked python examples/compare_predictions.py
w=$(mktemp -d)
uv run --locked ml-delivery --workspace "$w" demo --algorithm logistic-regression --run-id first
uv run --locked ml-delivery --workspace "$w" status --run-id first
```

The first example lowers mean absolute error from 5 to 2 USD. Six business units fall short of the specified ten, so the result still has a blocker. The second example fits synthetic renewal data. Read the split counts, candidate and baseline scores, gain, lower bound and decision together. Do not tune on final outcomes or promote a draft.

## Quality assessment

| Area | Judgment | Basis and constraint |
| --- | --- | --- |
| Contracts and reproducibility | Strong for local batches | Strict frozen records, schema exports, deterministic digests, split replay and journal bindings. Runtime identity covers source bytes in four packages. Even a file move can invalidate cached work. |
| Evaluation | Strong safeguards, uneven scope | Paired sampling and explicit support, holdout refusal, forecast backtests and matched comparisons are real assets. Different estimands, audit mechanisms and time assumptions require explicit labeling. |
| Correctness and recovery | Substantial evidence, bounded assurance | The suite exercises corrupted evidence, rollback, timeouts, overlap, restart and legacy records. A crash between committing claims and publishing a file can intentionally leave a consumed cohort without a report. |
| Modularity | Good package direction, crowded internal modules | The import contract enforces dependency direction. Delivery owns 9,571 of 23,732 package Python lines at the release. Scheduling, model catalog and CLI concerns are concentrated. |
| Analyst usability | Useful examples, fragmented interfaces | The same person must understand field mappings, policy, snapshot IDs, plan digests and separate comparison methods. The score export includes training and audit partitions. A threshold reason explains the assigned class only. |
| Distribution and verification | Strong local checks, incomplete CI parity | Five versioned wheels, clean installation and source rebuild checks exist. GitHub runs a smaller set. The workflow checks out a read-only token and builds wheels, but does not run the full clean-install matrix or Devloop council itself. |
| Scale and security | Suitable for a controlled local workspace | In-memory frames, full-panel sorting, serialized model jobs, trusted Python artifacts and local database authority limit deployment. Production throughput, privacy controls, independent approval and tenant isolation require separate proof. |

The test count gives evidence of exercised paths. It cannot establish source truth, representativeness, adoption, forecast quality, intervention value or service reliability. No line-coverage percentage or production performance target is inferred.

## Findings in priority order

### Correctness and identity

1. **An aliased outcome could count twice.** On v0.1.1 two different row keys for the same entity, cutoff and outcome passed `compare` and `freeze`, with the comparison returning 12 rows and no blockers. The subsequent audit refused the panel. The new [plan check](../packages/ml_framework/src/ml_framework/assessment.py) validates the same identity before any score or claim. It still requires stable source identifiers.
2. **Time representation could change evidence.** A feature 100 ns after the cutoff passed validation with the same digest. Python comparisons across a repeated clock hour could accept a later instant or reject an earlier one. Offsets containing seconds could serialize lossy values and create two valid seals for the same panel. The [shared timestamp type](../packages/ml_framework/src/ml_framework/timestamps.py) checks precision and offset representation. Audit ordering uses UTC, original supported offsets survive serialization, and retries verify the persisted digest. Preserve old records. Reconcile any historically ambiguous times with source data before relying on them. Lost precision cannot be recovered from the stored value.
3. **Several evidence paths answer different questions.** In the regression test, 100 rows of one entity improve by 1 and ten single-row entities each worsen by 2. Row-weighted gain is +80/110. Equal-entity gain is −19/11. Both calculations are correct. The next report schema should name the estimand, sampling unit, metric direction, denominator, time window, baseline, uncertainty method, excluded draws and group support. Unknown historical fields must stay unknown.
4. **The incumbent check needs a cross-snapshot entity test.** In [releases.py](../packages/ml_delivery/src/ml_delivery/releases.py), `_tabular_evidence` checks overlapping training and validation row keys and ordering. `_reserved_review` also checks declared entities for random and entity splits. Construct two snapshots where a returning account gets new row keys. Measure whether a purported new-account validation includes an incumbent training account. This is a review question. No incorrect activation was demonstrated.

### Coupling and operations

5. **Job discovery is order dependent.** [Discovery](../packages/ml_delivery/src/ml_delivery/scheduling.py) loads installed entry points into a dictionary by name. With two synthetic providers of the same name, reversing enumeration changes the winner. Inventory names and distribution versions before importing anything. Reject ambiguous names consistently, keep unrelated jobs available and expose an actionable configuration error. Test both orders with zero calls to either conflicting loader. This finding remains open.
6. **A pure calculation was available only through delivery.** A finance analyst bringing external scores had to depend on a package that also brings model runtimes, storage and HTTP. The local change moves the types and calculation into the engine, keeps delivery imports, and checks an isolated base installation. The new engine profile still installs pandas. Lazy imports remove its startup cost on this path.
7. **Scaling limits occur before distributed training.** CSV inspection reads whole input, normalization and splitting materialize frames, historical reconstruction sorts inputs, and the audit writer holds a transaction during scoring. The claims lookup scanned all prior observations. The new index addresses the last issue only. Repeatable comparison got faster on the smallest measured case and slower on the largest. See [the full table](engine-evidence.md).
8. **Trusted artifacts and trusted jobs are executable code.** [Artifact loading](../packages/ml_adapters/src/ml_adapters/artifacts.py) checks bytes before deserializing trusted joblib payloads. A digest says nothing about who produced the bytes. For a shared deployment, bind approved producer, immutable inputs, code, runtime and artifact in a verifiable manifest. Isolate execution, restrict storage and use separate identities for build, review and deployment. Never accept arbitrary artifact uploads into this loader.

## What should own what

The current stack has a useful one-way dependency rule. Preserve it and narrow each caller's interface. The following layout is a target. Keep existing import paths as thin compatibility modules until the GTM consumer and installed examples have migrated.

```text
consumer repositories                     sector definitions, thresholds and actions
  ├── notebooks / batch clients ────────► ml_framework.assessment
  └── CLI / scheduled jobs ─────────────► ml_delivery
                                          ├── application services and policy checks
                                          ├── composition of ports with ml_adapters
                                          └── task-specific calls into ml_framework

ml_framework                               pure data, training and evaluation
  ├── data / time / splitting / profiling
  ├── catalog / search / runtime identity
  ├── classification / regression / clustering / forecasting
  └── assessment / promotion statistics / calibration / monitoring

ml_adapters                                snapshots, artifacts, journals, registry, transports
ml_contracts                               stable wire types, validation, schema versions
ml_http                                    independent bounded HTTP transport
```

| Refactor | Boundary and migration | Proof before retiring a path |
| --- | --- | --- |
| Evidence | Keep `compare(plan, rows)` side-effect-free. Give monitoring and historical ranking calculations equally small modules. Move private file helpers shared by assessment, brief and business baseline into an evidence store. | Compare golden JSON, digests, late-label counts and rejection reasons. No CLI, adapters, database or estimators on a calculation-only import. |
| Training | Keep task-specific fit and evaluate functions. Extract a common run service for input binding, start, cache inspection, artifact persistence, readback and finish. Inject narrow snapshot, artifact and journal protocols using the existing local implementations. | A cached run must independently revalidate its artifacts. Exercise cancellation, crash after save, stale lease, changed library and same ID with different inputs for each task. |
| Catalog | Separate static model descriptions, alias resolution, optional construction, search spaces and runtime fingerprinting behind the current catalog API. Resolve by canonical algorithm and task. | All 16 released entries and 20 task bindings resolve identically. Compare old aliases, tuned parameter names, unsupported extras, duplicate registration and fingerprint mutations. |
| Scheduling | Extract occurrence planning and runner inventory first. Move lease renewal, fenced completion, notification outbox and retraining orchestration separately. Keep a facade for `Scheduler`. | Replay missed ticks and replacement schedules. Inject lost lease, duplicate runners and notification timeout. Exactly one generation may commit. |
| Storage | Let adapters own SQL, files and object representations. Keep activation and claim decisions in services with one transaction per decision. Retain compatibility helpers such as `ml_contracts.sqlite` while consumers import them. | Read a previous database, migrate twice, interrupt migration, compare complete keys and verify the same release under all aliases. |
| Interfaces | Split command parsing by use case and return typed service results to CLI, Python and report renderers. Move dataset demos and connectors out of required imports first, preserving command names. | Re-run documented commands from installed wheels. Test machine JSON, exit codes, redaction and report totals against Python output. |

Use a Python protocol only where a second implementation, a fault test or an external boundary needs one. Avoid a universal estimator superclass. A cluster assignment, a ranked call list and a multi-step forecast have different inputs, outputs and failure modes. Share run identity and evidence conventions while retaining those differences.

### Contracts for the next implementation

Keep direct Python calls usable before adding a client library or service. Move types to the contracts distribution only when a second package needs to exchange them independently. Separate transport versions from modeling decisions.

| Boundary | Inputs → outputs | Failure contract |
| --- | --- | --- |
| Source to snapshot | Dataset schema, revision, key, known-at time, expected totals → immutable manifest and rejected-row diagnostics | Refuse inconsistent keys, availability, control totals or lineage. Preserve rejected counts and reasons. |
| Snapshot to training | Verified snapshot, feature definitions, split rules and recipe → fitted artifact, predictions by full key and training receipt | Record all exclusions and preprocessing fit scope. Reject stale cache bindings or changed dependencies. |
| External or internal scoring to evidence | Expected panel, method versions, baseline, outcomes and unit rules → matched result and support counts | Reject missing, duplicate, late or incomparable inputs. Keep insufficient support visible as a blocker. |
| Review to publication | Immutable evidence, authority, destination, generation and idempotency key → read-back receipt | Check authority at commit, reject stale generations and reconcile unknown completions before retrying. |

Keep the framework free of account stages, tax rules, workbook addresses and audience-specific thresholds. A new application should provide a typed definition of its population and outcome, adapters from its source and to its reporting surface, a fixed reference method, and fixtures for rejection and replay. Exercise the package first with a static fixture, then a historical shadow run, then an independent readback. No stage by itself permits an external write.

## Cross-domain acceptance tests

**Go to market.** For a weekly review, define the candidate population before scores arrive. Preserve opportunity, account, cutoff, rule version, source revision and the later availability time of both scores. Use a fixed weekly capacity and mature 30-day outcomes. Report eligible, scored, missing, immature and excluded cases separately, plus hits at capacity, share found, uncertainty over accounts and calibration by segment. Compare with the actual existing rule. Keep seller intervention effects and CRM writes outside the evaluation. The current ranking example covers a single cutoff. Multi-week aggregation and exposure bias require additional work.

**Financial forecasting.** Compare an expense estimate against a frozen budget for the same cost center, period, currency, reporting basis and close revision. Track posted, corrected and known-at dates separately. Reconcile totals to a decimal or minor-unit ledger in the consumer. Use floating-point MAE only for the statistical loss. Show signed bias, exposure-weighted loss and horizon-specific errors separately when required. A period shared across units can create correlated shocks. Use rolling origins and justify a time-block or hierarchical uncertainty method before drawing inference. Irregular fiscal periods and external future covariates require work beyond today's balanced forecast calendar.

**Financial simulation.** A paired scenario study asks how two policies behave on identical simulated paths. Freeze path ID, generator version, seed, assumption set, time grid and scenario version. Compare outcomes within path first and report the distribution across paths. Preserve exact monetary reconciliations separately. The retirement planner in the local financial-model repository documents paired market paths in `docs/risk-analysis.md`. This is a useful example of the requirement. Integration with that planner remains untested. Keep simulated futures separate from observed labels. Do not feed simulated years to the independent-entity audit or equate simulation precision with real-world certainty.

**Statistical analysis.** Reproduce a fixed reference against repeated measurements using an explicit independent unit, estimand, missingness rule and sampling design. Compare the result with a hand calculation and an independently implemented reference. Distinguish predictive assessment from parameter inference, hypothesis tests and causal estimation. Survey weights, blocked resampling, multiplicity and treatment assignment need their own reviewed methods. Reject unsupported designs at the application boundary.

## Delivery order and decision gates

| Order | Work owned by | Exit condition |
| --- | --- | --- |
| 1 · Local implementation | Engine and delivery maintainers | Pure matched assessment, deterministic parity, identity and retry fixes, supported install profiles, restored legacy state and consumer rehearsal. See the evidence note. |
| 2 · Resolve ambiguity before extending automation | Release and scheduler maintainers | Reproduce the incumbent entity case. Decide and document the desired split guarantee. Reject ambiguous job inventory before loading providers. Keep these as separate small changes. |
| 3 · Second consumer | Analyst and finance application owner | An independent analyst can reproduce a frozen budget comparison without delivery dependencies or editing framework source. Reconcile totals, units, revisions and blocking cases. Record time and errors. |
| 4 · Evidence interfaces | Statistics and data owners | Version a comparison descriptor and label-availability record. Carry exclusions and support to every renderer. Preserve v0.1.1 bytes, reject incompatible baselines and reproduce a late-correction replay. |
| 5 · Measured decomposition | Runtime maintainers | Extract one catalog or scheduler responsibility per PR with characterization tests. Add import checks for forbidden upward edges. Confirm the GTM catalog and both registered jobs, `sla-check` and `outbox-drain`, before each consumer update. |
| 6 · Scale only after measurement | Platform and operations | Measure elapsed time, peak memory, writer wait and post-failure readback at the consumer's actual workload. Try ordered, partitioned input and bounded workers on disjoint workspaces. Keep publication serialized and fenced. Retain the serial default until results match and the gain justifies complexity. |
| 7 · Managed deployment | Named service and security owners | Establish access isolation, quotas, signed execution inputs, retention, health and alert semantics, destination idempotence, independent readback and timed rollback in a nonproduction environment. |

For larger-than-memory work, partition by a stable key, validate control totals and uniqueness across partitions, and preserve global ordering for temporal purges. A worker must not see future facts or fit preprocessing across folds. Merge sufficient statistics only for metrics that support it. Averaging independent batch AUCs cannot recover global ranking. Compare against the serial oracle on skew, ties, duplicates across partitions, missing keys and out-of-order corrections. A faster run that changes a decision fails the gate.

**Operating decision** · Use the released system for controlled exploration and the local candidate for review. Preserve previous environments, snapshots, models, control databases, analytical data and receipts together. Keep field deployment on hold until a named owner accepts the source history, statistical design and tested recovery. No consumer adoption follows automatically from a framework release.
