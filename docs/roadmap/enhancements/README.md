# ML Framework enhancements after 1.0

Use this plan to decide which comparison to trust, recover a sealed result and
simplify maintenance without changing the meaning of past work. It starts from
the 1.0.0 packages at `ef80989` and the publication record at `31461ca`.
The [original register](../README.md) remains the history of that release.

Use the [current installation guide](../releases/stable.md) for new installations.
The [1.1.0 installation and recovery guide](stable.md) preserves the earlier procedure.

## Local candidate result

The [completed register](tasks.csv) covers 44 tasks across 14 milestones.
The [local decision](evidence.md#local-disposition) records the conditions
for using the 1.1.0rc1 candidate. Use the [package verification record](candidate.md)
to find the frozen revision, manifest and recovery checks. No GitHub
release or consumer rollout is part of this record.

## Inspect the register

From a synced Python 3.12 checkout, these commands read local CSV files only.

```sh
.venv/bin/python scripts/roadmap.py --enhancements
.venv/bin/python scripts/roadmap.py --enhancements --batch
.venv/bin/python scripts/roadmap.py --enhancements --ready
.venv/bin/python scripts/roadmap.py --enhancements --task N05b
.venv/bin/python scripts/roadmap.py --enhancements --check
```

The summary shows remaining person-days, progress, current assignments and holds.
`--ready` lists Planned tasks whose prerequisites are recorded complete.
`--batch` suggests one per free owner role, skipping busy named assignees.
It prefers P0, then P1, then P2, breaking ties in register order. It cannot
inspect unrecorded work or allocate a machine. Check actual paths and available
people before starting. A failed read invalidates the whole view. Repair the
reported field or restore the matching registers from Git and check again.

The initial [44 tasks](tasks.csv) span [14 milestones](milestones.csv).
The initial 73–138 person-days sum implementation, tests, integration and review
once per task. These are planning estimates. They exclude external waits,
publication and staffing commitments. Re-estimate remaining work after the first
batch and weekly using actual effort, blocked time and rework. Use the summary
for current totals. A milestone closes when every task has verified evidence.

## Original parallel work plan

| ID | Owner | First deliverable | What it unlocks |
| --- | --- | --- | --- |
| N01a | Methods | Freeze the question, incumbent, unit and decision rule before calculating results | Forecast, group and baseline tests |
| N05a | Audit | Reproduce a lost report from 12 spent observations | Atomic sealing and recovery by plan ID |
| N06a | Runtime | Reproduce inventory drift under one runtime fingerprint | Run inventories and workload design |
| N07a | Architecture | Pin API and receipt fixtures and reproduce nested mutation | Configuration, scheduler, provider, promotion and guide work |

With fewer contributors prioritize the statistical protocol and the lost report.
Start a successor as soon as its own prerequisites clear. For example, N05b can
start after N05a even while N01a is active. Do not wait for a whole batch.
N07a feeds several branches. Review its fixtures early to prevent rework.

### What parallel work could save

The table models the initial register with interchangeable contributors.
The two columns use every low or every high estimate. They exclude waits,
contention and unplanned work. Use them to compare staffing scenarios only.

| Concurrent contributors | Low scenario in working days | High scenario in working days |
| ---: | ---: | ---: |
| 1 | 73 | 138 |
| 2 | 43 | 83 |
| 4 | 27 | 55 |

To reproduce, start all rows as Planned without named assignees. At day zero
and after each completion, fill available slots from the front of the batch.
Reserve each started lane until its estimate elapses. Advance to the earliest
finish, mark all tasks finishing then complete and repeat until N14c finishes.
This simulation uses whole tasks. It assumes immediate review within each
estimate. Keep actual schedules separate from this calculation.

## Integration sequence

The five areas below group the review findings. Task dependencies determine
start order. Numbers name milestones, not planned versions. An owner in the
[milestone register](milestones.csv) owns the outcome, risk and recovery action.
Use the [task register](tasks.csv) for the scope, acceptance test and proof.

| Area | Work | Integration decision |
| --- | --- | --- |
| Decision quality | N01 references and weights, N02 series support, N03 critical groups, N04 application checks | Can a reader explain why a better score can still require a hold? |
| Reproducibility | N05 sealed reports, N06 dependency inventory | Can another process recover the original bytes and distinguish the original environment from today's? |
| Modular design | N07 configuration and interfaces, N08 scheduling, N09 providers, N10 promotion | Can we move each responsibility without changing old inputs, decisions, authority or retry behavior? |
| Usability | N11 entry paths and installation | Can an automated reader install, run and recover using the guide shipped with the source? |
| Capacity | N12 local performance and storage | Does the measured workload justify a change at equal correctness? |

**Join at N13.** Integrate completed branches locally, retaining their tested
commits. N13a requires the provider, promotion, guide and capacity results and
their prerequisites. Run the combined studies, restore a prior generation and
review CI cost. A demonstrated need for a different database or worker model
leads to a separately scoped proposal. A supported decision to stay local
closes the investigation. Failed integrity checks stay open.

**Qualify at N14.** Freeze the candidate source only after the verifier and user
instructions are present. Record a source revision, lock, build environment and
artifact manifest. Independently verify installed wheels, rebuilds, upgrade and
restoration against those inputs. Redo affected checks after any change.
N14c closes the local review only. Publication, live access, activation,
consumer changes and any change to the [support policy](../stable.md) remain separate.

## Proof required before integration

### Use the right comparison

- **N01** — Use the [pinned bike hours](../public-inputs.md) and
  [calendar models](../../../models/bike/). Check 17,379 rows and 3,292,679 rentals.
  Train on the first 10,427 observed hours, validate on the next 3,476 and reserve
  the final 3,476. Use calendar features only. Recalculate mean absolute error
  in rentals per hour from the same validation keys. The review observed 199.60
  for the training median, 119.72 for the training median by hour and workday,
  113.30 for Ridge and 137.13 for the forest. Compare rounded results and explain
  deviations. One window cannot establish future superiority.
- **N02** — Freeze the [sampling design](../sampling.md) and [primary claim](../inference.md).
  Use three independent series, three origins and 24 hours per origin. Enumerate
  all eight equally likely combinations of a constant gain of +0.5 or −0.5 per
  series, relative to scaled error 1. The legacy 100-event, 5% policy qualifies
  one of eight panels under this zero-mean design. Preserve that replay. For an
  explicit rule requiring more than three independent series, withhold all eight.
  Show the estimate and reason. Never turn a support check into activation authority.
- Before trials, record seeds, replication count, target precision and acceptable
  error by design. Include null, useful gain and adverse cases, shared shocks and
  overlapping horizons. Report eligible, withheld and invalid counts separately.
  Estimate false recommendations over all null trials and among supported trials,
  power under the alternative and binomial uncertainty. Mark empty denominators
  unknown. A rule that always withholds fails the supported positive control.
- **N03** — Compare a constant 0.5 probability with 54 correct and six inverted
  binary predictions, one per entity, with balanced labels in each group.
  Both pass a minimum of five. Reference minus candidate Brier loss is +0.15
  overall and −0.75 in the smaller group. A declared zero-harm limit should
  withhold the recommendation. Treat group checks as safeguards. Extra endpoint
  claims require a separately reviewed multiplicity procedure.
- **N04** — Replay the [three studies](../pilots.md) against independent
  calculations. Preserve the GTM exclusions and outcome windows, the first
  signed close in cents and the unequal histories yielding −19/11 per entity
  versus +80/110 per row. Keep business rules in applications. Use synthetic
  cases and verified public extracts from Kaggle, Hugging Face and the Government
  Data CLI. Keep network downloads outside the offline suite. If an input is
  unavailable, hold its replay and continue unrelated work.

### Preserve evidence and interfaces

- **N05** — Start at [evaluate](../../../packages/ml_delivery/src/ml_delivery/assessment.py).
  A postcommit failure can hide the result ID. Retain the plan ID independently.
  Commit the report bytes, byte checksum, typed digest and complete claim set
  together before disclosure. After a crash recover by plan ID without fitting or
  comparing again. Verify all identities before exclusive export. A precommit
  abort leaves no new claims. A postcommit failure leaves exactly one recoverable
  report. Preserve consumed historical claims even if the old file is missing.
  Never roll back to a pre-seal backup to reuse a cohort.
- **N06** — Hold the interpreter and selected libraries fixed. Use synthetic
  inventories varying packaging, python-dateutil and typing-inspection plus
  added tzdata. Compare a cache hit with a fresh run. Preserve the successful
  attempt's original inventory. Report any drift independently of prediction
  parity. Keep environment values, URLs, private paths and tokens out of evidence.
- **N07–N10** — Start with [compatibility fixtures](../interfaces.md). A change
  to source may require a fresh runtime ID. Previous JSON, contract digests,
  documented 1.x APIs and supported reads must survive. Keep computation in
  the engine and storage in adapters. Separate calendar logic from jobs,
  fingerprinting from registration and evidence from the transaction that
  authorizes a change. Verify [leases](../execution.md) and [approval and rollback](../authority.md)
  at each boundary. Protect receipts and business rules throughout.

### Test the operator path and the machine

- **N11** — Use [repo-clarity](../../../.agents/skills/repo-clarity/SKILL.md).
  Follow each guide from a clean installation. Include the expected result,
  the refusal path and its remedy. Keep a link to the version-specific evidence
  record. Preserve earlier guides as history. No manual exercise is required.
- **N12** — Use the [local comparison](../scaling.md) and [recovery protocol](../reliability.md)
  as references. Record host, available memory, load, data width, skew and cache
  state. Recreate the serial scoring and comparison portion at 10,000, 40,000
  and 80,000 rows with half as many entities, one holding a quarter of rows,
  and 1,000 resamples. Separate this from full training, writing and recovery.
  Alternate trial order. Report medians, ranges, peak memory and failures.
  Compare clean and interrupted jobs with matching inputs and receipts.
  Set capacity and stopping criteria per host and workload. Retain the
  [single-writer storage choice](../storage.md) pending new evidence.

## Manage execution

1. One integrator edits the registers. Before claiming work, check Git worktrees,
   branch notes, current processes and the active rows. Record one assignee and
   set Active. Use a separate local branch and worktree per task under the
   projects directory. Keep environments, fixtures and temporary stores private.
   One writer owns each file set. Serialize shared edits, heavy benchmarks,
   the combined verification run and changes to any one workspace.
2. Follow [AGENTS.md](../../../AGENTS.md). Run Devloop tier planning against the
   fetched base. For tiers 1 and 2, use council design before implementation and
   independent council review on the final change. Write state invariants first.
   Reproduce failures before fixes and characterize behavior before moving it.
   Run focused tests locally. Update the owning guide and leave branch notes.
3. Use Planned, Active, Review and Done. For Held, give the exact unblock action
   in `hold`. Clear it on return to Planned. Active and Review reserve the lane
   and assignee. A target date is optional. P0 protects correctness or a gate,
   P1 delivers core work and P2 investigates alternatives. All are in scope.
4. Inspect evidence before recording Done. Store `local@commit`, `review@record`
   or `drill@record` with a durable identifier. Retain the revision, reviewer,
   inputs, commands, expected and actual results, limitations and disposition.
   Keep failed attempts. If proof fails, reopen affected descendants together.
   The checker verifies structure only. It never follows references.
5. Run `devloop tasks verify --task enhancement-roadmap` for register changes
   and full `devloop verify` before integration. Group related local commits
   into reviewable changes within the size rule. Keep required GitHub checks.
   Push only with authorization, once per reviewed revision. Record remote
   attempts and job seconds separately from local effort. Never reuse a result
   after its inputs change. No CI exception carries over from 1.0.
