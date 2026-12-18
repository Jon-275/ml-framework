# ML Framework implementation plan

**Scope** · This is the original estimate and implementation sequence. Use the milestone PRs and verification records for actual delivery status.

**Goal** · Give an analyst a repeatable way to compare a model with the current method. Give an operator enough evidence to deliver the right predictions, refuse an unsafe change and recover the previous version. Prove it with a renewal review in GTM Toolkit and a 24-hour electricity demand forecast that runs independently.

Start with the [reproduced activation defect](activation-reproduction.md). A draft without a frozen baseline became active in a synthetic workspace. Deliver this fix to GTM as soon as it passes review. Waiting for both pilots would leave GTM on the affected version.

Use the [task register](implementation-backlog.csv) for owners, dependencies, estimates and acceptance tests. R01 through R12 refer to the [design recommendations](refactor-plan.md#delivery-sequence). The baseline is ML Framework `9e22694` and GTM Toolkit `e63bc8df`. Confirm both before starting.

## What goes to GitHub

Plan for **five ML Framework PRs and two GTM Toolkit PRs** through the pilots. These are review targets. Keep task branches, experiments, checkpoints and intermediate GTM updates local. Include the planning documents with M1. Each milestone must pass on its own and have a clear way back.

| Milestone | Local tasks | What a reviewer must be able to do | Engineering days |
| --- | --- | --- | ---: |
| M1 · Protect activation | A01–A06 | Train a draft, see why activation failed, activate an eligible run once and recover a verified predecessor from a clean install. | 9–16 |
| G1 · Protect GTM | G01 | Install GTM with the merged M1 revision, replay an old workspace and check both scheduled jobs. | 1–3 |
| M2 · Bring your own data | B01–B05 | Start a decision, inspect a CSV, correct errors, freeze the input and export results. See missing requirements before running anything. | 9–15 |
| M3 · Reproduce a comparison | C01–C04 | Compare two tasks against frozen references. Explain which observations qualified, why a result passed or failed and how to reproduce it. | 10–17 |
| M4 · Deliver and recover | D01–D05 | Detect a changed value after delivery, recover a lost acknowledgement without duplication and restore the last authorized version in a simulation. | 10–18 |
| M5 · Prove reuse | E01–E03 | Read a decision brief, trace each figure and run the demand forecast without GTM. Rehearse the renewal workflow against the same revision locally. | 6–10 |
| G2 · Run the renewal pilot | G02–G03 | Install GTM with the merged M5 revision. Compare the proposed call list with the existing rule at the same capacity, without writing to CRM. | 4–7 |

The 26 tasks total **49–86 engineering days**. These are initial effort estimates, not elapsed time. They include local tests and integration. Devloop configuration work, review queues, additional review rounds, access to real data and the wait for outcomes are separate. Re-estimate after A06 using actual effort, review size and runner time. Never infer an adoption date from engineering effort.

## Parallel work on the local machine

The diagram shows integration order. Work can start once its task dependencies in the register are satisfied. Only G1 and G2 require a new GTM release pin on GitHub.

```mermaid
flowchart LR
  A[A01 baseline] --> M1[M1 activation]
  A --> B[CSV and contract prototypes]
  B --> M2[M2 data intake]
  M1 --> M2
  M1 --> G1[G1 safety update]
  M2 --> M3[M3 evaluation]
  M3 --> M4[M4 delivery]
  G1 --> P[G02 local renewal trial]
  M3 --> P
  M4 --> M5[M5 reports and demand pilot]
  P --> M5
  M5 --> G2[G2 renewal pilot]
```

1. **Capture the baseline once.** QA records fixtures, commands, import paths and expected results in A01. Demonstrate the defect locally. Keep its regression test with the repair so the integrated branch stays green.
2. **Start four independent tasks.** Modeling owns A02, release engineering owns A05, contracts owns B01 and data engineering owns B02. B01 uses separate files until A02 settles the shared model interface. With fewer people, finish the safety work first.
3. **Split runtime and examples.** After A02, runtime owns A03 and QA owns A04. Product starts B04 against the draft contract. Integrate only A tasks into M1. Rehearse G1 locally before opening M1.
4. **Run G1 alongside M2.** After M1 merges, GTM takes the exact merged revision. The ML team finishes data intake. Start C01 and C02 in separate worktrees after A06. C03 can test evaluation rules against B01 fixtures. Merge the shared runner before wiring in evaluation.
5. **Overlap delivery and pilots.** D01 can start after B03. D03 can start once the comparison contract is stable. After C04, build the demand fixture and GTM renewal trial in parallel with recovery tests. G02 supplies a local trial to E03. G03 waits for M5 to merge.

Use one local Git worktree per active task under `the local projects directory`, with separate environments, data stores and output folders. Use local branches such as `local/m1-a03`. Keep a named integration branch per milestone. Assign one writer to each shared schema, CLI entry point, dependency lock and generated export. Queue overlapping edits with the integrator. Limit simultaneous full test suites to what the machine can run reliably.

Make small local commits for tests, implementation and cleanup. Record the base revision, changed files, results, remaining risks and next owner in an ignored handoff note. Use `work/` in ML and `.devloop/notes/` in GTM. Retain local checkpoint refs until the merged revision passes verification. Keep raw data, credentials and model artifacts out of Git. Local branches share a disk, so use the project's approved backup process for long-running work.

## Devloop and council review

The planning check used Devloop 0.15.0. GTM passed `devloop doctor` and `devloop council check`, but `devloop council plan` selected zero reviewers for the proposed paths. Its base contained no role cards. ML Framework had no `devloop.toml`. A successful configuration check alone cannot demonstrate review coverage.

Use the [ML tasks](../.devloop/tasks.json) and GTM Toolkit’s own Devloop tasks. Validate each set with `devloop tasks check` before exercising the listed commands. Devloop dependencies are local to a repository. The integrator verifies the merged M1 and M5 revisions for G1 and G2 respectively.

Before product work, prepare each repository's local configuration and role cards in an isolated worktree. Map ML gates to its existing workflow. Preserve GTM's configured checks. Verify the proposed roles against sample paths for activation, statistics and storage. Include both old and new paths for moved files. Narrow the file lists, review the templates as `.devloop/tasks.json` in their respective projects and write the named tests first. Do not run automated push or merge loops. If governance setup needs a separate review, give it its own PR and revise the estimate.

Use the [GTM risk tiers](https://github.com/Jon-275/gtm-toolkit/blob/e63bc8df37e97d20eac2df2f2c37d0fb2d81f25c/docs/repo/audit/GTM_AUDIT_PROGRESS.md) for both projects during planning. Treat milestones affecting evidence, statistical tests, reported figures or rollback as tier 1. Until the base configuration reliably selects reviewers, assign all five roles manually. Before coding, record their design constraints. Before merge, use independent reviewers who did not design the change. Require reproducible evidence for serious findings and recheck later changes against prior probes. A design review cannot clear a release.

### Decisions from the local design review

| Area | Implementation constraint and proof |
| --- | --- |
| ML and statistics | C03 and E02 freeze data availability, split membership, estimator parameters, seed and comparator before evaluation. Change future observations and verify earlier predictions stay fixed. Require the complete 24-hour comparison grid. Keep tuning and calibration separate from the final holdout. |
| GTM and RevOps | G02 uses a fixed number of calls only for an offline comparison. Preserve the full Monday list. Test a one-call limit with customers at 0.60 risk, days 90 and 91, overdue and unknown renewal dates. Test 29 and 30 held-out churners plus the skill and high-risk checks. Show both ARR time bands. Keep unavailable estimates null and explain why. |
| Integrations | In G01, stop and upgrade all workers sharing `control.sqlite` together. Test interrupted replacement, tampered source and worker restart. Recheck lease, generation, authority and digest under the workspace lock. Restore an eligible predecessor as a new generation. |
| Architecture and user experience | A03 uses one service for all activation paths. Inject a crash between receipt and pointer updates and prove recovery yields a consistent pair. Return the original receipt on replay. Show “Activation blocked. Model is a draft. Approved baseline missing. Current model unchanged.” For an active legacy draft, report that scoring stopped and offer a verified restore. |
| Security and claims | D04 denies substituted artifacts, forged approvals, cross-tenant requests and unauthorized targets. Test for zero network calls by default and no planted secrets in reports or errors. State which evidence comes from a simulation. Keep failed renewals visible for manual review. |

GTM retains its [promotion rules](https://github.com/Jon-275/gtm-toolkit/blob/e63bc8df37e97d20eac2df2f2c37d0fb2d81f25c/docs/decisions/learning-loop-and-promotion.md). Compare the first challenger with the rule. Require the model-specific event count, gain, deadline and passing evidence for every applicable tenant. Test one pending tenant and a duplicated approver. Preserve distinct ML and RevOps approvals. Until the required randomized exploration exists, shadow evidence cannot qualify a model. Preserve the audited exception process. Keep these rules in GTM so the electricity forecast stays independent.

## First implementation checkpoint

| Inspect | Required behavior |
| --- | --- |
| [Model contract](../packages/ml_contracts/src/ml_contracts/model.py) and [release service](../packages/ml_delivery/src/ml_delivery/releases.py) | Keep statistical comparison separate from permission to activate. Verify the exact frozen reference and policy. A favorable metric cannot override a missing requirement. |
| [Registry](../packages/ml_adapters/src/ml_adapters/registry.py), [scheduler](../packages/ml_delivery/src/ml_delivery/scheduling.py) and [serving](../packages/ml_delivery/src/ml_delivery/serving.py) | Exercise CLI, API, scheduled activation and rollback. Refusal preserves the pointer and generation. A retry cannot activate twice. Block operational scoring of an old unauthorized version while preserving its records. |
| [Automation](../tests/test_automation.py), [forecast releases](../tests/test_forecast_releases.py) and [workflow](../tests/test_run_workflow.py) | Cover stale leases, interrupted writes, incompatible receipts and a missing predecessor. Keep negative draft fixtures. Give positive examples explicit, verifiable baselines. |
| Installed packages | Check contracts alone, tabular, forecast and full GTM profiles. Run outside the source tree. Verify both commands and all five distributions. Preserve the current consumer version range unless both repositories explicitly migrate. |

**Stop condition** · If a refused activation can change active state, or a historical record silently gains authority, hold both releases. Restore only a verified predecessor. If none qualifies, suspend automated scoring and use the documented manual process.

## Local verification and release procedure

**At each task**, run focused tests including a failure case. At integration, review the combined diff against the last accepted milestone. Have a second reviewer challenge the model comparison, a runtime reviewer inject a failure and the application owner check that the result supports the intended decision. Record unresolved findings before preparing a push.

**For ML Framework**, run the full local equivalent of [Verify ML Framework](../.github/workflows/verify.yml) on the integrated revision with Python 3.12. Use a fresh demo workspace. Run locked dependency sync, lint, format, types, import boundaries, schema checks, offline tests, all wheel builds and the demo. Add the clean installation and recovery checks from M1. Record the revision and test results.

**For GTM Toolkit**, rehearse every milestone in a disposable GTM worktree. The five packages under `packages/ml_*` come from ML Framework. Update them with the release script. Never edit the imported copies. GTM owns its top-level tests and guides. Pay special attention to catalog, search space and validation tests that refer to source paths. Preserve their checks when moving code.

Run the following from the disposable GTM root with a clean ML checkout. During rehearsal, use the committed local candidate. For an adoption PR, check out the exact reviewed upstream merge in a separate clean worktree and set `ML_SOURCE` to that directory. Verify the selected revision against the merge record before updating.

```sh
set -eu
ML_SOURCE="${ML_SOURCE:-../ml-framework}"
test -z "$(git -C "$ML_SOURCE" status --porcelain)"
test -z "$(git status --porcelain)"
sha=$(git -C "$ML_SOURCE" rev-parse HEAD)
.venv/bin/python scripts/ml_release.py --source "$ML_SOURCE" --update "$sha"
uv lock
uv sync --locked
uv run --locked python scripts/ml_release.py --source "$ML_SOURCE"
```

Check the resulting lock diff, run focused consumer tests and install the application. Measure the cumulative diff against the last GTM pin at **every** rehearsal, including the pending work before commit. Confirm with `devloop size --base origin/main` on the committed candidate. Run full `devloop verify` on each adoption candidate. Include the required change fragment, `devloop changelog check` and `devloop pr-open` before pushing. Repeat verification if the merge revision differs from the rehearsal.

**Size rule** · GTM aims for about 800 weighted lines per PR. Imported source can make a single pin large. If the trial approaches that limit, separate the pin from application work or introduce an earlier verified intermediate pin. Keep each revision installable. Follow the repository exception process only for an indivisible change. Split an ML milestone if it needs independent rollback or reviewers cannot evaluate it coherently. Update the cost estimate before adding PRs.

**At the remote**, push one reviewed branch per milestone and open its PR when ready. Avoid draft pushes, routine branch refreshes and separate paid review commands. Collect feedback from all configured reviewers on the latest revision. Address it locally in one round, retest and push the combined fixes. Follow GTM's reply and resolution rules. Merge only after required checks and reviews pass. Confirm main is green before promoting the revision downstream.

**Recovery** · Record the last approved source pin, lockfiles, environment, model, output digest and active generation before adoption. Rehearse a code revert and an independent model rollback. Never roll back to the known activation defect with automation enabled. Reconcile uncertain writes before retrying. Verify a known batch after restoration and preserve the original receipts.

## CI and review costs

| Workflow sample | Summed job time | Current triggers relevant to this plan |
| --- | ---: | --- |
| [ML verification](https://github.com/Jon-275/ml-framework/actions/runs/50362936202) | 2 min 24 sec | Branch push, PR opening and main push. An update to an open PR can trigger two runs. |
| [GTM framework checks](https://github.com/Jon-275/gtm-toolkit/actions/runs/50364599328) | 34 min 43 sec | PR opening or update and main push. Parallel jobs consume runner time together. |

With one initial push per milestone, no corrections and the same durations, five ML PRs would use 36 minutes and two GTM PRs would use 138 minutes 52 seconds on those workflows. Updating GTM twice instead of after all five ML milestones would avoid **six GTM runs, about 3 hours 28 minutes** of cumulative runner time.

These two samples exclude other checks, hosted reviews, cancellations, retries and provider billing rules. They cannot establish a dollar saving. Log actual job seconds by workflow, PR count, pushes, review rounds and available billed usage after each merge. Compare the first two milestones with this estimate. If duplicate ML runs are material, propose running PR checks and main pushes only, cancelling superseded PR runs while preserving every main check. Keep existing checks in force until that change is separately reviewed.

## Criteria for expanding beyond the pilots

- **Renewals** · Freeze the cohort, cutoff, segment definitions and call capacity. Compare precision, share of losses found, calibration and exclusions with the existing rule on mature outcomes. Report expected exposure separately from the effect of outreach. Keep CRM writes disabled.
- **Demand** · Use identical meter timestamps and multiple forecast origins. Report absolute error in the declared power unit and scaled error by meter. Report insufficient independent series and undefined scales. Label synthetic demonstrations clearly.
- **Decision** · Record the named business, data and operating owners, comparison thresholds, unresolved blockers and a timed recovery result. An independent reviewer must reproduce both results. Keep live validation pending until mature outcomes and the required evidence exist. A merged PR does not authorize production use.

Defer **M6** (F01–F02, 5–9 days) until a pilot needs multiple dependent models. Keep serial execution until a benchmark justifies concurrency. Defer **M7** (H01–H02, 5–10 days combined) until a named consumer needs a managed destination or report publication. Approve each integration independently. These four tasks are outside the seven-PR estimate.
