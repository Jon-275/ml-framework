# Integrate the locally qualified ML and allocation workflows

## Scope

This review records the local qualification from `80e5716` and planning
commit `c6322cb`. It predates publication. The owner subsequently approved
one PR per qualified release with the `large-pr-approved` exception.
See the [verified releases](../releases/stable.md#verified-releases) for the
actual grouping and [current installation](../releases/stable.md) for 1.4.0.

The [implementation register](tasks.csv) identifies the proof for each
task. Use [the planned stack](prs.csv) for the original order and rollback
actions. Keep the following additional splits or replacements with their
parent scopes. Integrate with merge commits after reviewing each actual
base and diff. Do not submit the aggregate as a single oversized change.

| Scope | Additional branch or final candidate | Reason |
| --- | --- | --- |
| Forecast support | `fix/forecast-replay` | Rebuild the paired incumbent comparison at the commit boundary. |
| Scoring | `fix/score-readback`, `fix/scoring-status`, `release/scoring-replay` | Verify silent-write recovery and CLI status. Supersede both earlier candidate tips. |
| Providers | `refactor/factory-assembly` after `refactor/factory-binding` | Review fingerprint construction separately from import resolution. |
| Scheduling | `fix/scheduler-readback` | Check the persisted occurrence, attempt, lease and notice before reporting success. |
| Capacity | `test/storage-summary` | Compare all repetitions and reject invalid losses. |
| Staffing | `fix/staffed-objectives`, `fix/partial-continuity` | Keep idle sellers outside book shares and retain protected work on partial diagnostics. |
| Delivery | `fix/approved-revision`, `fix/verified-target`, `fix/canonical-plan`, `fix/predecessor-draft` | Protect ownership generations, validate targets and make exchange order reproducible. |
| Trials | `fix/timeout-record`, `fix/coverage-counts` | Retain stopped observations and all eligible accounts. |

## Review by outcome

1. Check the [integrity patch](../releases/1.1.1.md) first. Reconcile exact
   identifiers and physical Parquet schemas before rerunning affected jobs.
   Existing rounded inputs cannot be restored from saved digests. The patch
   increased local latency in both measurement orders.
2. Check [scoring and activation](../releases/1.2.0.md). Test both feature
   projections and historical labeled calls. Compare original operations
   through registry readback. Never infer statistical support for old records.
3. Check [runtime and business studies](../releases/1.3.0.md). Keep delivery
   at least once, require receiver deduplication and retain serial execution.
   Distinguish forecast, probability, ranking and experimental conclusions.
4. Check [territory construction and ownership](../releases/1.4.0.md).
   Run the [disposable application](../../allocation.md) from matching source.
   Keep failed or provisional layouts out of approved plans. Detailed outputs
   are private. The identity labels and receiver simulate a local review.
   A balanced book supplies no evidence of increased sales.

## Verification and rollback

At each package revision run the locked checks, build the five matched
packages, reproduce the source rebuild, check the installed profiles and
walk the paired upgrade and restore in the linked evidence. Independent
review covered core design, security, operations, data and statistical
validity, documentation, planner and manager concerns. Preserve failed
first attempts and the follow-up regression tests in review.

For a failing upgrade stop writers, isolate the failed copy, and restore
the prior complete backup with the matching software. Reconcile destination
receipts and consumed claims before retry. For code rollback revert dependents
before predecessors. Keep affected automation suspended. For a delivered plan
use a separately authorized inverse against the verified current generation.

Remote PR creation, hosted checks, merges, tagging, release asset verification
and changing the installation route all remain outside local qualification.
See [the release sequence](delivery.md) for those steps.


## Local revision map

Read the source at the exact build revision and the measurements at its
evidence revision. The two revisions differ by evidence and guidance.
The aggregate integration branch also updates the execution register.
The evidence files link to SHA-256 manifests and state the comparison limits.

| Candidate | Build | Evidence | Offline tests | Extra checks on each wheel route |
| --- | --- | --- | ---: | ---: |
| 1.1.1 | `570c258` | `0878ac7` | 2,071 | 31 |
| 1.2.0 | `af50eb5` | `e9bff96` | 2,095 | 75 |
| 1.3.0 | `d44fc2e` | `c3983dd` | 2,163 | 102 |
| 1.4.0 | `b54e6b6` | `9789220` | 2,381 | 218 |

Each release ran the eleven configured Devloop gates, the separate workflow
wheel build and demonstration, eight profile checks, two combined extras
installations and two upgrade rehearsals using direct and rebuilt artifacts.
The last column covers different feature-specific checks in each row.
Do not add the rows as independent tests.

The [allocation trials](../releases/1.4.0.md#bound-the-assignment-exercise)
report incomplete coverage and search limits. One attempt stopped on
memory pressure. The repeat retained all 48 observations. Stopped searches
do not prove optimality. Dense verification was faster than indexed screening
in this synthetic exercise. The 10,000-account, ten-seller case left
8,480 queued under both repair and retention.

## Local merge rehearsal

The aggregate branch exceeds the review size limit. The table shows one
possible sequence of local tips for splitting review. Each weight counts
the incremental additions and deletions against the cumulative merged tree,
with tests at half weight rounded up and the configured exclusions. After
the evidence stack, carry the remaining register and navigation changes as
a separate documentation review.

The rehearsal used isolated Git objects and produced the exact candidate
tree at each P gate. It tested integration order and size only. Full gates
ran on the four combined candidates. Before remote use, review every actual
base and branch diff, combine small dependent corrections where they fit,
and ensure every proposed intermediate head is independently green.
An earlier row may depend on a later correction for safe operation.
Use the qualified builds for evaluation and keep earlier tips out of service.

| Scope | Local tip | Weighted lines |
| --- | --- | ---: |
| Plan | `c6322cb` | 715 |
| GRID | `bfda91d` | 213 |
| TIME | `5046e3d` | 74 |
| KEY | `2f70165` | 189 |
| GAIN | `297d198` | 127 |
| GUIDE | `3244be6` | 39 |
| PAIR | `b1899fe` | 341 |
| P1 | `570c258` | 60 |
| E1 | `0878ac7` | 263 |
| SCORE | `9875361` | 83 |
| TRACE | `65adcbc` | 227 |
| METHOD | `9a88445` | 348 |
| SUPPORT | `db46da1` | 758 |
| Forecast-replay | `dc23635` | 457 |
| AUDIT | `f4d8d1d` | 160 |
| UX | `e11a7f4` | 215 |
| Readback | `456a5b8` | 88 |
| P2 | `af50eb5` | 43 |
| E2 | `e9bff96` | 419 |
| LEASE | `90d57f6` | 506 |
| NOTICE | `a5797f5` | 287 |
| Fencing | `f913f0e` | 599 |
| PROVIDER | `0de3023` | 321 |
| Assembly | `ff9d96e` | 798 |
| RUN | `b94e8e6` | 100 |
| COST | `5399dd3` | 177 |
| Summary | `59bd6b2` | 111 |
| DELTA | `d9e2663` | 169 |
| FUNNEL | `3407691` | 233 |
| MONEY | `2414b70` | 218 |
| STUDY | `ffe39a2` | 155 |
| P3 | `d44fc2e` | 39 |
| E3 | `c3983dd` | 499 |
| GTM-A | `46cf5b1` | 723 |
| GTM-A2 | `fa7d8cc` | 203 |
| GTM-B | `0e0b7ef` | 711 |
| GTM-C | `5ddb1ff` | 614 |
| GTM-D | `befc4ba` | 733 |
| Staffing | `9caaebd` | 10 |
| GTM-D2 | `733c33e` | 444 |
| Continuity | `a10ba35` | 16 |
| GTM-E | `d8d5b36` | 539 |
| Revision | `e703d2d` | 34 |
| GTM-F0 | `ce48e1a` | 196 |
| GTM-F | `03f5247` | 514 |
| Trials | `772a7d0` | 101 |
| Denominator | `9ea7c08` | 18 |
| GTM-F2 | `6c526aa` | 349 |
| Target | `2941752` | 171 |
| Canonical | `94466e6` | 126 |
| Inverse | `b49a73e` | 186 |
| P4 | `b54e6b6` | 39 |
| E4 | `9789220` | 412 |
