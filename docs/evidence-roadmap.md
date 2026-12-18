# From validation scores to a release decision

The first release after 3350a5b targets local analysis and batch workflows. A developer can reproduce experiments. An analyst can compare actions at fixed capacity. A release operator can stop a change when the reserved sample disagrees. Customer actions stay with the consumer.

## Delivery order

| Milestone and local tasks | Owner | Demonstration required before merging |
| --- | --- | --- |
| E1 · Reliable validation (units, export) | Statistics and analyst experience | Repeat six accounts fifty times. Show six independent units and insufficient event support. Verify both classification and regression. Reconcile every exported key with its training, validation, audit or purged assignment. |
| E2 · Independent release evidence (holdout) | Release engineering | A validation winner loses on reserved outcomes. Prove an unchanged registry, one decision on retry and no observation reuse. Check successful release, legacy records and interruption during commit. |
| E3 · Historical replay (history, baseline) | Data engineering and operations | Replay a cutoff with late corrections. Freeze both rankings before outcomes, match every observation, and report how many eventual losses each ranking found for the same call budget. |
| E4 · Follow-up and distribution (monitoring, release) | ML operations | Reconcile missing and immature outcomes, estimate calibration by score band, inspect distribution shift, verify all wheels in clean environments and rehearse rollback. |

Run the five independent tasks locally in worktrees. Holdout integration depends on units. Commit failing tests before implementation on each branch. Collect the changes into four reviewable milestone branches. Use Devloop tasks for scoped checks and Devloop verification on each integrated candidate. Include full regression, installed distributions and an independent council review on the last head. Keep reports and drafts in ignored notes. Resolve every serious finding before requesting merge.

## Remote budget

Only push a verified milestone, once, with one PR against the last merged main commit. Keep fixes local until all reviewers finish, then push the consolidated response. Check remote main and required checks before each merge. Use merge commits. Count Actions job seconds and review rounds separately. With the existing workflow, four PR openings and four main merges ordinarily start eight verification runs before retries. No remote task branches, periodic pushes, draft PRs or automatic merge loop.

Publish the five matching wheels, source distributions, SHA-256 sums and limitations as one GitHub prerelease after the final merged revision passes. Verify the downloaded assets. Use the first available 0.1.x patch that preserves consumer ranges. Avoid reusing a tag. No package index publication, consumer pin change, customer writes or production activation is part of this release.

## Field validation and later milestones

1. **E5 · Real pilot.** GTM operations supplies point-in-time opportunity histories, current prioritization scores and closed outcomes with source dates. Agree on the question before looking at outcomes. Which opportunities progress in the next 30 days at the current weekly review capacity? Freeze the rule, owners, cohort, missing-score treatment, segments, cutoff dates, minimum event support and practical improvement. Train only on mature history. Collect later snapshots in shadow mode and keep the last window untouched. Compare hit rate, share of progressions found and calibration by segment. Require uncertainty over accounts, independent replay and a documented decision. Report unknown observations separately. Measure the effect of seller interventions in a separate prospective experiment.
2. **E6 · Analyst adoption.** Have a new analyst complete a timed import, review and export with a fresh file. Measure completion, mistakes and time. Add a guided configuration flow where they struggle. Provide model-specific reason codes with tests against known feature contributions. Threshold labels alone cannot explain a prediction. Calibrate on a dedicated development window, then verify on mature outcomes. Review drift triggers with operators before wiring notifications.
3. **E7 · Managed delivery.** A named consumer supplies throughput, recovery and access requirements. Benchmark serial execution first. Require authenticated roles, tenant isolation, protected artifacts, monitoring, an idempotent destination, readback and a timed rollback drill before enabling external writes. Introduce concurrency only if the measured workload needs it.

Stop if the source history cannot establish what was known, the reference changes, the sample is inadequate, or rollback cannot be verified. Keep the current business process. Preserve the control database, analytics database, snapshots, artifacts, installed packages and original receipts together. Restore the previous environment against its matching backup in isolation before resuming. Never reinterpret a prior row-based result as account-level evidence.
