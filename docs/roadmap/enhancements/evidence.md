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
