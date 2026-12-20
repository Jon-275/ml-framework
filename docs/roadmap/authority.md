# Approve one local release operation

M22a defines an optional control for one trusted operator. Use a new model
identity before its first comparison. Stop writers, keep a consistent backup
and upgrade every writer together. The workspace owner controls the host,
reviewer identity, trusted code, clock and backups. An alias records who
reviewed the operation. It provides no authentication.

| Family | Eligible for review | When to stop |
| --- | --- | --- |
| Binary classification and regression | Active contract with a frozen baseline and completed run | Missing reference, ineligible validation or unsuccessful reserved review |
| Forecasting, clustering and other tasks | None in this path | Keep the evidence for analysis and withhold activation |
| Any draft, development or paused contract | None | Prepare and evaluate a separate active contract |

Enrollment survives expiry and revocation. Unenrolled models retain their existing procedures.
Review the run, source snapshot, artifact, model, policy, runtime, incumbent and reviewer.
Stop on missing or inconsistent evidence. Any change requires a new review.

- One approval permits one committed decision during its UTC window, including the start
  and excluding the end. A blocked or unsuccessful comparison also spends approval.
- Activation requires an automatic 0.2.0 policy, eligible validation and a fresh passing
  reserved panel. A disabled policy can record a blocked comparison. A committed
  reserved failure consumes the observations. An abort rolls back claims and approval
  use. Retrying can repeat evaluation. Never tune against an aborted run.
- After a lost reply, check the original receipt and current generation before retrying
  identical inputs with the same operation ID. Replay cannot advance the pointer.
  Preserve claims and restore complete generations. Never mix restored and live files.
- Restoration requires fresh authority for a verified predecessor and advances the
  generation. Suspend automated scoring if no predecessor qualifies.

## Use the local Python path

Use [the registry controls](../../packages/ml_adapters/src/ml_adapters/authority.py)
on a private copy with unique operation IDs and an independent reviewer alias and UTC expiry.

```python
from ml_adapters import authority
from ml_delivery.releases import promote_run, proposed_change, rollback

authority.enroll(root, model.model_id)
request = proposed_change(root, model, "compare-1", run_id)
```

Check every field against the independent record before recording approval.

```python
authority.approve(root, request, reviewer, expires)
receipt = promote_run(root, model, policy, run_id, "compare-1", reviewer=reviewer)
```

To withdraw unused authority call `authority.revoke(root, "compare-1")`.
For restoration omit the run ID from `proposed_change`, supply the predecessor
model and a new operation ID, then repeat review and approval. Use
`rollback(root, model.model_id, "restore-1", reviewer=reviewer)` when the
approved operation is `restore-1`. The scheduler and CLI have no reviewer
input. Keep automated activation off for enrolled models.

## Distinguish a review from a committed decision

[Promotion](../../packages/ml_delivery/src/ml_delivery/releases.py) verifies
the frozen reference and reconstructs both scores before calling the
[policy comparison](../../packages/ml_contracts/src/ml_contracts/promotion.py).
An eligible validation opens the reserved review only for active classification
and regression contracts. The [registry](../../packages/ml_adapters/src/ml_adapters/registry.py)
checks authorization again and commits the receipt, approval use, claims and
any pointer change together. After an interruption, retry the same operation
and verify its committed receipt before relying on the result.

From a locked checkout, run
`.venv/bin/python -m pytest -q tests/test_promotion_review.py` in disposable
test workspaces. Expect outdated and disabled policies to remain blocked,
insufficient events to retain the incumbent and an interrupted review to
leave the registry unchanged.

## Verify decisions and recovery

On December 19, 2026 UTC the [local tests](../../tests/test_release_authority.py)
passed 56 focused checks at `6b4658e`. The clean checkout at `47e6349` passed
`devloop tasks verify --task release-authority`. Repeat that command after
any change to the approval path.
Two disjoint synthetic 300-row populations reversed the direction of the
classification signal. The second eligible release replaced the first.
Restoration returned to the first release at generation three, preserving
120 reserved claims. Flipping only the second reserved panel instead kept
generation one and retained all 120 claims. A separate Ridge regression
used 60 reserved rows. These are control exercises, with no accuracy claim.

The tests changed individual pins and the reviewer, expired approval
inside the transaction and withdrew it while the comparison was pending.
Revocation after commit failed. The recovery drill interrupted approval
use, the first, middle and last new claim, release insertion, pointer
replacement, receipt insertion and commit where applicable. It also
discarded the acknowledgement after commit. A fresh registry reader
verified one qualified generation. Retrying a committed operation left
the database unchanged. These checks cover local transactions and
simulated failures. They cannot establish power loss recovery, external
reviewer identity or permission to deploy.

## Reconcile an interrupted promotion

A review cannot spend an approval. The registry verifies the lease, active
generation and current permission in the transaction that stores the release,
claims, pointer and event. It reads back the operation ID, input binding,
receipt bytes and reserved membership before commit. A failed readback
aborts the transaction.

If the reply is lost, retry with the same operation ID and inputs under
current authority. Check that the receipt and active generation agree with
history. A repeated request can return the original receipt even if a later
operation changed the active model. A mismatched operation or unexpected
claim requires investigation. Stop writes and restore the verified generation
instead of creating another approval to work around the discrepancy.

Run `.venv/bin/python -m pytest -q tests/test_release_authority.py` on
disposable fixtures to reproduce interrupted writes, revocation during
review, stale workers, acknowledgement loss and rollback.
