# ML Framework execution roadmap

Review the [local implementation](next-generation/implementation.md) and the
[next-generation roadmap](next-generation/README.md) for work after 1.1.
The [enhancement roadmap](enhancements/README.md) records the 1.1 work.

Read the [local integrity patch record](releases/1.1.1.md) for candidate checks and migration risks.

Review the [local 1.2.0 evidence](releases/1.2.0.md) before trying the candidate.

Review the [local 1.3.0 evidence](releases/1.3.0.md) before trying the candidate.

Review the [local 1.4.0 evidence](releases/1.4.0.md) before trying the candidate.

## Current installation

[Install and verify ML Framework 1.1.0](enhancements/stable.md).
Follow the guide to verify the downloads and install all five packages together.

## Original 1.0 plan

The registers below preserve the 1.0 scope, evidence and publication history.

The goal for 1.0 is a local Python engine that three independent teams can install, use and audit.
GTM must reproduce weekly rankings, finance must reconcile forecasts and scenarios, and a research
analyst must replicate a predeclared study. Source adapters, policy and business decisions belong
in consumers. Keep the statistical core independent of scheduling, delivery and operational state.

## Where to start

| To understand | Use |
| --- | --- |
| What each milestone delivers, its risks and how to recover | [Milestones](milestones.csv) |
| What to do next, who owns it and what proves completion | [Tasks](tasks.csv) |
| Who decides to release, what they check and how to roll back | [Releases](releases.csv) |
| Which files passed locally and how to recover | [1.0.0 local decision](stable.md) |

The [architecture review](../engine-review.md) and [test results](../engine-evidence.md)
describe the starting point. Version 0.1.1 was the previous prerelease. M01 and M02 have local
evidence. The assessment includes the engine changes, so the work sequence differs from commit order.

From the repository root after `uv sync --locked`, use the project’s Python 3.12 environment.

```sh
uv run --locked python scripts/roadmap.py
uv run --locked python scripts/roadmap.py --ready
uv run --locked python scripts/roadmap.py --task M03b
```

The summary shows each version’s status, completed task count, remaining person-days and holds.
Use `--ready` to choose work, then `--task` for the acceptance test, scope and dependencies.
To see a milestone's full scope, filter the task register by its three-character ID prefix.

Use the [analyst walkthroughs](../onboarding.md) to check an installation with synthetic data.

See [release authority](authority.md) before enrolling a new local model.
Use the [recovery runbook](reliability.md) to measure a workload on its host.

## Automated acceptance for 0.3.0

On December 19, 2026 UTC, the project owner removed the two manual exercises
from the release requirements. We skipped analyst timing, usability observations
and second-operator readback. Earlier records describe the original plan.

The automated run at `f14efd4` passed 35 checks across the two exercises and
the roadmap. In a synced checkout, run `devloop tasks verify --task automated-acceptance`
to repeat the checks, including the updated release rules.

- **M06c** checked both [extract assignments](../profile.md#facilitate-a-first-run).
  The blocked freeze left no snapshot. The other extract produced 1,600 matching
  keys, matching partitions and file hashes, and no operating authority.
- **M08c** checked [two clean replays](../history.md#reproduce-a-backfill-independently).
  Five of eight rows changed, including two timing-only corrections. The original
  rows and 4/2/2 split matched after replay. Interrupted reads produced no report.

Reopen the affected task and its dependents if a check fails. Human exercises
remain optional. Storage decisions, consumer permissions and release receipts
still require their own evidence.

## Application decisions for 0.8.0

The project owner closed M25c, M26c and M27c on December 19, 2026 UTC.
The [decision record](pilots.md#application-dependencies) clears the way
for M28c. The [local package checks](candidate.md) cover installation,
upgrade, rollback and recovery for M28c and M24c. See the
[1.0 decision](stable.md) for the subsequent release-scope waiver, operating
policy and independent checks. Production use and publication require separate decisions.

## Historical decisions for 1.0

1. **Version 1.0.0 is retired.** Its [support and recovery policy](stable.md) records
   the original scope. The release included the [scheduler and comparison work](0.1.2.md) and eight later stages.
2. **Keep GTM pinned.** The [independent budget replay](pilots.md) and
   [consumer upgrade rehearsal](upgrade.md) passed locally. GTM needs a separate
   dependency update. Check the [supported interfaces](interfaces.md) and
   [workspace access policy](trust.md) before any migration.
3. **Keep local operation simple.** The [scheduler trial](storage.md) favors SQLite for
   one local operator. Compare [Mac measurements](storage.md#mac-reference-for-one-local-job) by data size. Shared scheduling
   needs its own assessment. [Source reconciliation](../source-reconciliation.md) supports in-memory checks
   and bounded snapshot publication. [Trace a snapshot to its source](../source-reconciliation.md#trace-a-snapshot-to-its-source)
   to check its revision and controls. The [expense adapter](../source-reconciliation.md#qualify-a-consumer-adapter)
   passed the same synthetic checks as CSV. See how to [correct invalid input](../import-and-export.md#correct-a-failed-inspection)
   before you [check training coverage](../profile.md#check-training-coverage)
   and [review withheld summaries](../profile.md#understand-withheld-summaries).
   For historical inputs, [freeze a recipe and check a replay](../history.md#freeze-a-history-recipe).
   Check [what each training fold learns](../history.md#check-training-transforms)
   and [how to preserve times and IDs](../history.md#check-time-and-identity-boundaries).
   A second operator can [reproduce a backfill](../history.md#reproduce-a-backfill-independently).
4. **Declare the sampling unit.** The [sampling plan](sampling.md) covers the two
   weighting rules and the [cluster interval](sampling.md#check-a-paired-cluster-interval).
   [Reproduce the weighting reversal](pilots.md#reproduce-the-synthetic-comparison) with unequal histories.
   Review the [coverage limits](sampling.md#m09b-coverage-results) and
   [choose one primary comparison](inference.md) before seeing final outcomes.
   [Check the weighting and baseline](../comparison.md#check-what-a-gain-means) before comparing gains.
   [Freeze the search folds and budget](search.md) before fitting candidates.
   [Trace one Ridge prediction](diagnostics.md) to its source fields.
   [Compare scoring strategies](scaling.md) by workload size and hardware.
   [Choose fiscal periods and signed closes](forecasting.md) for each forecast origin.
   [Check calibration](../monitoring.md#check-calibration-on-later-outcomes) on separate final observations.
   [Audit fixed-capacity lists](../business-baseline.md#audit-several-decision-dates) across decision dates.
   [Review the assignment protocol](experiments.md) before interpreting a change in outcomes.
   [Verify paired simulation inputs](simulation.md) before you
   [compare terminal outcomes](simulation.md#compare-two-policies-on-shared-paths).
   [Reconcile the simulated ledger](simulation.md#reconcile-a-synthetic-cash-flow-ledger) to check each balance.
5. **Resolve saved models.** Check the [estimator inventory](estimators.md) before loading a provider.
6. **Protect retries.** The [execution rules](execution.md) describe job leases,
   notice delivery and crash recovery. Preserve these rules when separating planning
   from execution. [Trace a saved experiment](storage.md#trace-a-saved-experiment)
   before relying on a stored score.

## Delivery sequence

| Target | Main work | Decision before proceeding to release |
| --- | --- | --- |
| 0.1.2 | Comparison and correctness · M01–M03, M20a, M28a | Can we trust identity, replay and cost on the existing contract? |
| 0.2.0 | APIs, storage and pilot designs · M04, M19d, M23a, M25a, M26a–b, M27a | Can a second consumer work with the minimal engine? |
| 0.3.0 | Intake, features and lineage · M05–M08, M28b | Can we replay a historical decision after a correction? |
| 0.4.0 | Inference and simulation · M09–M12, M27b | Do independent estimates agree, and when must we withhold inference? |
| 0.5.0 | Training, forecasting and diagnostics · M13–M17, M25b | Can we train and select without consuming final evidence? |
| 0.6.0 | Runtime, storage and monitoring · M18, M19a–c, M20b–c, M21 | Does scale justify added complexity with the same answers and recovery? |
| 0.7.0 | Governance and recovery · M22, M23b–c, M24a–b | Who may operate and recover the local installation, at what scale? |
| 0.8.0 | Application decisions · M25c, M26c, M27c | Has the owner cleared all three dependencies for qualification? |
| 0.9.0 | Release candidate · M28c, M24c | Do supported installations survive upgrade and incident trials? |
| 1.0.0 | Stable local engine · M28d | Are stable interfaces, support, restore and final artifacts signed off? |

The [original milestones](../implementation-plan.md) and [evidence plan](../evidence-roadmap.md)
retain their IDs. M25 covers the E5 field study. M06, M10, M17 and M21 cover E6 analyst adoption.
M20, M23 and M24 assess E7 readiness. Enabling a managed service requires a separate decision.

## What every change must include

Use the [organization and clarity skill](../../.agents/skills/repo-clarity/SKILL.md) during
design and review. Start with the [package map](../../README.md#repository-guide).

- Before coding, identify the owner, affected callers and behavior to preserve.
- Capture existing behavior before a refactor. For a fix, reproduce the failure first.
- Update the guide with the code. Have a reviewer find the implementation and its tests,
  run the example where applicable and explain the result. Resolve unclear names or missing
  steps before marking the work Done.

## Maintain the registers

- Edit UTF-8 CSV in Git. Keep IDs stable and ordered. Append the next letter within a milestone
  and increment its count when splitting a task. Redistribute estimates, update dependencies and
  review scope changes together.
- Every planning cycle, review holds and the next release first. P0 is critical, P1 core work and
  P2 a lower-priority investigation or capability. Every row assigned to a release needs closure.
  A documented no-go closes only a decision that explicitly allows it. A failed test stays open.
- Choose one ready item per available owner. Record an agreed assignee and optional ISO target
  (YYYY-MM-DD). Roles are proposed responsibilities. No staffing or calendar commitments are assumed.
  Low and high are rough person-days including local tests and review. Totals include held work
  and the full estimate for each unfinished item once. External waits and publication time are extra.
  Re-estimate weekly using completed work, missed targets, dependency changes and remaining scope.
- Edit status from Planned to Active to Review to Done. Ready and Waiting are calculated for Planned
  rows from space-separated prerequisites. Active and Review require an assignee. Set Held with a
  concrete unblock action in hold, then clear it when returning to Planned. Obtain permission before any field trial.
- To close a task, verify its acceptance and record evidence in the same edit. Use local@commit
  for a tested revision, review@record for a decision, drill@record for a recovery log or
  pilot@record for independent readback. Use durable, non-sensitive identifiers. Keep date, reviewer,
  exact inputs, commands, expected and actual results, exceptions and disposition in the cited record.
  Reference controlled records without copying private data. The checker verifies format and
  consistency only. A person must inspect each reference. Before publication, reopen invalid work
  and reset affected descendants together. After publication preserve receipts and plan a correction.
- Run `uv run --locked python scripts/roadmap.py --check` and `uv run --locked python -m pytest -q tests/test_roadmap.py`.
  Review the diff for changed scope, sign-offs and estimates. Commit the updated registers.

## Review and release

Treat each item as one reviewable concern. Follow [AGENTS.md](../../AGENTS.md) for worktrees,
Devloop tier planning, council design before risky changes, failing tests, local verification and
independent review on the final revision. Split large changes before opening PRs. Keep handoffs local.
Run focused checks while iterating, then full Devloop verification. Push only after local review and
authorization, once per review round. Keep required checks. Record cumulative remote job seconds in
ci_seconds and published review rounds in rounds per version. Blank means unknown. Include retries.

## Publication record

On 2026-12-19 UTC the owner consolidated the nine development stages
from 0.1.2 through 0.9.0 into [v1.0.0](https://github.com/Jon-275/ml-framework/releases/tag/v1.0.0)
in the private repository. This publication decision is separate from the earlier
consumer signature waiver. The release tag resolves to `ef80989fa6c68e02eb1071ba31c87224e9641c9a`.
The [verification record](stable.md) followed the package revision. Consumer pins
and deployment permissions are unchanged.

Each included row points to 1.0.0 through `included_in`. Only 1.0.0 has a receipt.
No separate tag or package was issued for those nine stages. The release check
downloaded the five wheels, five source archives and SHA256SUMS. All ten filenames
and file digests matched the `direct/` entries of the [reviewed manifest](stable-sha256.txt)
after removing the directory prefix. The local constraints file stays in the build.
GitHub generates its own repository archives separately.

The register counts one published review round for [the integration PR](https://github.com/Jon-275/ml-framework/pull/15).
Its 714 job seconds cover the verification workflow on the PR and the merge
through publication. This excludes automated dependency graph updates and subsequent
record maintenance. These durations measure elapsed job time, not billed usage.

The checker validates consistency offline. Historical releases without inclusion
markers require completed work and receipts in sequence. The consolidated case
requires all tasks complete and the exact verified release revision. Before adding
a receipt, verify the tag, published release and downloaded files on GitHub.
Preserve existing receipts. Publish corrections under a new version.
