# ML Framework execution roadmap

The goal for 1.0 is a local Python engine that three independent teams can install, use and audit.
GTM must reproduce weekly rankings, finance must reconcile forecasts and scenarios, and a research
analyst must replicate a predeclared study. Source adapters, policy and business decisions belong
in consumers. Keep the statistical core independent of scheduling, delivery and operational state.

## Run a planning session

From the repository root with Python 3.12, use the following offline commands.

```sh
python3 scripts/roadmap.py
python3 scripts/roadmap.py --ready
python3 scripts/roadmap.py --task M03b
```

The summary shows each version's gate status, completed tasks, remaining person-days and holds.
Use `--ready` to choose work, then `--task` for the acceptance test, scope and dependencies.
To see a milestone's full scope, filter the task register by its three-character ID prefix.

Start from the [review](../engine-review.md) and [evidence](../engine-evidence.md). The planning
baseline is v0.1.1. M01 and M02 have local evidence on the architecture and engine branches.
M01 records the assessment after the extraction as well as its baseline. The dependency order
describes the work independently of Git ancestry. Preserve the [earlier M1–M7 plan](../implementation-plan.md)
and [E-series evidence](../evidence-roadmap.md) under their original IDs.

## First two decisions

1. **Qualify 0.1.2.** Start M03a and M03b separately. Decide whether the incumbent must exclude
   returning entities before changing validation in M03c. Run M20a in parallel to explain the
   measured slowdown. M03d rehearses recovery. M28a joins the paths in a disposable workspace.
   A new defect or an unacceptable performance result needs a fix and fresh proof before sign-off.
2. **Set the 0.2 boundary.** Start M04a, M26a and M27a while the fixes are reviewed. Require
   independent finance replay before extracting the next interface. Bring in the weekly GTM
   contract after the entity decision. Test old imports, a new install and a downgrade before
   retiring any facade. Keep GTM's existing pin until its own adoption review.

## Delivery sequence

| Target | Main work | Decision before proceeding to release |
| --- | --- | --- |
| 0.1.2 | Comparison and correctness · M01–M03, M20a, M28a | Can we trust identity, replay and cost on the existing contract? |
| 0.2.0 | APIs and pilot designs · M04, M23a, M25a, M26a–b, M27a | Can a second consumer work with the minimal engine? |
| 0.3.0 | Intake, features and lineage · M05–M08, M28b | Can we replay a historical decision after a correction? |
| 0.4.0 | Inference and simulation · M09–M12, M27b | Do independent estimates agree, and when must we withhold inference? |
| 0.5.0 | Training, forecasting and diagnostics · M13–M17, M25b | Can we train and select without consuming final evidence? |
| 0.6.0 | Runtime, storage and monitoring · M18–M19, M20b–c, M21 | Does scale justify added complexity with the same answers and recovery? |
| 0.7.0 | Governance and recovery · M22, M23b–c, M24a–b | Who may operate and recover the local installation, at what scale? |
| 0.8.0 | Independent application trials · M25c, M26c, M27c | Can independent teams reproduce results and decide whether to adopt? |
| 0.9.0 | Release candidate · M28c, M24c | Do supported installations survive upgrade and incident trials? |
| 1.0.0 | Stable local engine · M28d | Are stable interfaces, support, restore and final artifacts signed off? |

## Maintain the registers

- [Milestones](milestones.csv) hold baseline, desired outcome, primary risk, recovery and scope count.
  [Tasks](tasks.csv) are the editable work queue. [Releases](releases.csv) name the accountable
  role, acceptance gate, recovery action, receipt and actual remote usage. Edit as UTF-8 CSV in Git.
  Keep IDs stable and ordered. Append the next letter within a milestone and increment its count
  when splitting a task. Redistribute estimates, update dependencies and review scope changes together.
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
  concrete unblock action in hold, then clear it when returning to Planned. Recruit the analyst for
  M06c early and secure permission for M25c–M27c before scheduling those pilots.
- To close a task, verify its acceptance and record evidence in the same edit. Use local@commit
  for a tested revision, review@record for a decision, drill@record for a recovery log or
  pilot@record for independent readback. Use durable, non-sensitive identifiers. Keep date, reviewer,
  exact inputs, commands, expected and actual results, exceptions and disposition in the cited record.
  Reference controlled records without copying private data. The checker verifies format and
  consistency only. A person must inspect each reference. Before publication, reopen invalid work
  and reset affected descendants together. After publication preserve receipts and plan a correction.
- Run `python3 scripts/roadmap.py --check` and `uv run --locked python -m pytest -q tests/test_roadmap.py`.
  Review the diff for changed scope, sign-offs and estimates. Commit the updated registers.

## Review and release

Treat each item as one reviewable concern. Follow [AGENTS.md](../../AGENTS.md) for worktrees,
Devloop tier planning, council design before risky changes, failing tests, local verification and
independent review on the final revision. Split large changes before opening PRs. Keep handoffs local.
Run focused checks while iterating, then full Devloop verification. Push only after local review and
authorization, once per review round. Keep required checks. Record cumulative remote job seconds in
ci_seconds and published review rounds in rounds per version. Blank means unknown. Include retries.

Work can overlap across releases. A release enters Review only after all its work is Done and all
earlier publications have receipts. Held flags a direct hold. Waiting covers other unfinished gates.
The release owner checks the gate and rollback against the exact revision, then records
`v0.1.2@abcdef1` (substitute the actual version and published Git revision) only after verifying
the remote tag, release and artifacts. Recorded is a manual assertion. Nothing here authorizes
publication, live writes, automatic promotion, managed deployment or a consumer upgrade.
