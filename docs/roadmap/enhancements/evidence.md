# Local verification record

Use the [task register](tasks.csv) to find the tested revision for each
result. These checks use Python 3.12 on a single Mac. Start each replay
from the named revision and a disposable directory. Run the test files
below with `.venv/bin/python -m pytest -q` from the locked checkout.
The integration coordinator checked branch results and recorded the
commits. Task completion tracks local work. Candidate review, publication
and consumer use are separate decisions.

## Decision checks

| Work | Reproduce | Result and limit |
| --- | --- | --- |
| N01 | [Bike protocol](bike.md) and [weighting check](../inference.md) | All four held-out validation errors matched. Changing reserved labels left the fits and predictions unchanged. Row and entity weighting change the sign of the result. |
| N02 | [Sampling checks](../sampling.md) and `tests/test_forecast_support.py` | One of eight sparse panels met the old rule. The new check withheld all eight at the declared four-series floor. This floor is a test condition. |
| N03 | `tests/test_group_assessment.py` and [group safeguards](../../comparison.md#check-for-harm-within-groups) | A 0.15 overall reduction in Brier loss hid a 0.75 increase in six entities. Zero tolerated harm withheld the result. Equality, overlap, missing outcomes and extra looks were checked separately. |

## Recovery and compatibility

| Work | Reproduce | Result and limit |
| --- | --- | --- |
| N05 | `tests/test_audit_recovery.py` | A stopped process left 12 claims and no export. All 25 interrupted writes rolled back. Reopening a stopped copy recovered the exact sealed bytes without reuse. Historical claims with missing exports remain spent. |
| N06 | `tests/test_inventory_commit.py`, `tests/test_inventory_review.py` | All four families retained attempt metadata. In binary replay, three changed versions and an extra distribution could coexist with 180 identical predictions. Read [inventory access](../trust.md) before sharing. |
| N07 | `tests/test_compatibility_baseline.py`, `tests/test_submission_identity.py` | 128 call signatures checked. All four submission families resisted nested edits. Shallow copies failed all four negative controls. |
| N08 | `tests/test_scheduler_planning.py`, `tests/test_job_providers.py`, `tests/test_worker_recovery.py` | Checked fold, gap, skip, duplicate providers, expiration and lost replies. A second worker completed once. The stale worker could not replace the receipt. Receivers must deduplicate effects. |
| N09 | `tests/test_provider_baseline.py`, `tests/test_estimator_providers.py`, `tests/test_factory_plugin_runs.py` | Replayed identities across interpreters and reinstall order. The caller check caught extra parameters on Grant. N06c reopened and moved permission to InventoryGrant. All 52 tests including the caller check then passed. |
| N11 | [Install procedure](install.md), `tests/test_enhancement_install.py` and `tests/test_onboarding.py` | First local 1.1.0rc1 rehearsal at cb5bd43 matched 6, 11, 36 and 63 installed distributions in each build path. Earlier 1.0.0 receipts keep their own checks. |
| N12 | [Capacity protocol and results](capacity.md) | 45 trials at three sizes and 15 profiles. Peak RSS reached 539.70 MiB. No fleet sizing or shared scheduling claim. |

## Execution controls

Use one task checkout per writer. Keep the planning estimates until a
comparable human effort record exists. Elapsed parallel machine time is a
poor proxy for person-days. Costs include a repeat of the N06c and N09c
checks after the constructor regression. No remote jobs were requested.

## Application replays and promotion

- **N04** — Follow the [public ranking check](../public-inputs.md#verify-the-enhancement-replay)
  and [financial and statistical replays](../pilots.md). Four lists gained
  14.75 recorded wins per list on average. Account-weighted Brier error
  increased. The synthetic forecast saved 350 cents of absolute error per
  pair with only two centers. One entity supplied 100 favorable observations
  in the statistical example. Each of these results has limited scope.
- **N10** — Run `tests/test_release_authority.py` and
  `tests/test_promotion_review.py`. An injected last-write failure originally
  allowed the approval to be spent without its event. The registry now reads
  back the binding, operation and complete reserved claims inside the same
  transaction. Revocation during review, lost replies, stale completion and
  rollback were checked in isolated fixtures.

## Rechecks after independent review

The coordinator reopened affected tasks and their dependents at 059c7dd
and 6a39788. For repeated checks the register identifies the combined
revision. The earlier commits and receipts remain in history. Use
`git log --first-parent --oneline be2fce6..HEAD` to follow the order.

| Finding | Correction and check |
| --- | --- |
| A loss of one unit vanished when two large averages were subtracted. | 5d736ab computes exact paired gains through the policy comparison. The loss now blocks at zero and passes at a limit of one. Legacy report bytes are unchanged. |
| Silently ignored SQLite writes could leave incomplete evidence. | d563266 and 1104817 read back each transaction. Four audit faults and nine inventory faults now refuse completion. Synthetic triggers model dropped writes under a trusted local operator. |
| Explicit null settings prevented valid forecasts from replaying. | bac07a9 uses the same defaults at decision and review. All 8,000 forecast trials reproduced the [registered outcomes](forecast-trials.jsonl) byte for byte. Four series did not ensure 5% control. |
| Equal hits could conceal a tie swap. | da678a3 checks the ranking function's selected IDs privately. Aggregate results alone cannot detect every swap. |
| A receipt could have unexpected claims under a second operation. | 4f715e0 exercises both directions of the claim lookup. All eight release authority tests passed. |
| Repeated metadata headers passed the installer check. | 9647504 rejects ambiguous names and versions. Both corrected wheel paths at 1f6230b passed the [guide and inventory checks](install.md). |

The combined recheck at a3e33c6 passed 71 cases covering recovery, inventory,
group decisions, submission identity and 1.x signatures. The capacity summary
matched its retained trial data. Independent forecast rechecks, the public
inputs and finance replays used the same designs, data and thresholds.

## Combined replay

Operations review at 69daaed exposed three faults in disposable workspaces.
The coordinator reopened twelve rows at 40a7488, retaining the original
results. Frozen plan reads now refuse pipes and links (8269bf5). A result
with an inventory must arrive as a typed value. The journal checks the
digest of the value it will persist (7102658). Legacy writes without
inventory still accept strings.

A simulated fault after the release event could leave a spent approval
with no active model. The last read now checks the complete pointer,
release, approval and claims, including the empty set on rollback
(a8e7e18). Deleting the pointer or approval and replacing the release
each left zero committed events, pointers, spent approvals and claims.
All three retries succeeded. These checks assume a trusted local store.

At d05c0af, 183 focused cases passed. Run the following from the
locked checkout with the [pinned inputs](../public-inputs.md) in
`work/sources`. Run the tests listed in the application section above
and `tests/test_submission_identity.py`, `test_compatibility_baseline.py`
and `test_consumer_interfaces.py` under `tests/`.

```sh
.venv/bin/python -m scripts.check_opportunities
.venv/bin/python -m examples.bike_validation
.venv/bin/python -m scripts.check_repeated_measures
```

All three outputs matched the first integrated run byte for byte.
The ranking replay withheld week five and lost 0.003171285 in paired
Brier gain despite higher list yield. The finance replay matched the
600 to 250 cent reduction. Two centers cannot support wider inference.
Equal weighting across the eleven entities gave −19/11 dollars. Pooling
the 110 rows gave +80/110. No decision changed. The bike replay left
165 absent hours unfilled and 3,476 reserved hours unused for fitting.
Ridge beat the calendar reference by 6.422376 rentals in validation MAE.

All 128 checked signatures and four contract digests matched the 1.0.0 wheels.
The [fixture](../interfaces.md) covers 118 guide and example calls plus
10 compatibility signatures. Binary classification, regression, clustering and forecasting
retained predictions through interruption and retry. All 35 CLI commands
passed help checks, including the new recovery command. The binary runtime
digest changed from `8874f125a9fe` to `0b060a9a9d35`, and forecasting from
`7615a399422f` to `9a7e445aef5d` (prefixes from the two local environments).
Both include code and version identity. Start new work with new IDs.
Historical runs keep their own identity and unknown inventory.

The offline build on 394c81f passed the [installation and guide checks](install.md)
for both wheel paths. AutoARIMA logged six fit warnings per horizon on each path. Qualification
repeats these checks on the frozen revision.

## Local disposition

**Keep 1.1.0rc1 as a qualified local candidate for one trusted operator.**
The [package record](candidate.md) identifies the source, verified files,
installed replay and restore. Keep 1.0.0 with its original backups and
support policy. Use separate stopped copies for evaluation. Do not give
a candidate writer access to a live workspace on this evidence alone.

| Decision | Evidence and remaining limit |
| --- | --- |
| Compare decisions against an explicit reference. | [Application studies](#application-replays-and-promotion) reproduced both favorable and adverse results. They establish neither causal lift nor consumer adoption. |
| Require adequate independent support. | [Forecast trials](../sampling.md) gave 68 false recommendations in 1,000 four-series null trials. A four-series minimum cannot promise 5% error control. Keep sparse, overlapping or dependent evidence on hold when the design requires independence. |
| Recover a sealed report using the original plan. | [Recovery checks](install.md#upgrade-and-restore-a-disposable-generation) preserved old claims and new bytes. Missing historical bodies remain unavailable. Protect plan IDs and inventory access. |
| Retain SQLite with a single local writer and serial execution. | [Workload measurements](capacity.md) and [recovery trials](../storage.md) support this Mac and the tested workloads. Recheck after a change in data size, width, host or scheduling requirements. Shared writers, power loss and remote effects remain unqualified. |
| Keep the remote verification gates. | The [CI review](ci.md) found no evidence justifying reuse between events. The combined stack needs separate reviewable changes for remote integration. |

Core, domain, operations, security and claims reviewers all returned safe
local verdicts on `dd46db8`. The one final test coverage finding is covered
by the [supplemental regression](candidate.md#council-follow-up). Devloop
requires a real PR number to validate a PR report. No PR status was issued.
The local verdict grants no tag, publication, activation, consumer upgrade
or change to the support policy.

The final independent check at `3198bd6` traced all 43 predecessors and
the 69 dependency links among them to local proofs. It rechecked all
15 artifact hashes, source files and installed copies, the independent
replay, review outcomes and scope limits. The supplemental changes after
the frozen revision affect only evidence, register entries and one test.
