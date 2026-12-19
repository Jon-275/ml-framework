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

Enrollment persists when approvals expire or are revoked. Keep unenrolled
workspaces on their existing procedures. Historical receipts do not grant
new authority. Stop on a missing record or a failed integrity check.

1. Review the saved result, source snapshot, artifact, model, policy,
   runtime and incumbent. Verify the intended operation and reviewer.
   An approval permits one committed decision. Activation requires an
   automatic 0.2.0 policy, eligible validation and a fresh passing reserved
   panel. A disabled policy can record a blocked comparison. A committed
   reserved failure consumes the observations. If the transaction aborts,
   its claims and approval use roll back. A retry can repeat evaluation.
   Keep the same inputs and operation ID. Never tune against an aborted run.
2. Use the approved operation during its UTC window. The start is inclusive.
   The end is exclusive. Changing any input requires new review. Unattended
   callers without approval must stop. A committed comparison spends its
   approval even if the model stays unchanged.
3. Revoke unused authority to prevent a decision. If a decision committed
   first, preserve its receipt. Revocation cannot undo a completed change.
4. To restore, review the exact verified predecessor against the current
   generation. Use a fresh operation and approval. Restoration advances
   the generation. If no predecessor qualifies, suspend automated scoring.
5. After a lost reply, inspect the original receipt and the current generation
   before retrying the same operation. A replay reports the prior outcome.
   It cannot move the active pointer again. Preserve claims and history on
   recovery. Never mix files from different generations.

## Use the local Python path

Use [the registry controls](../../packages/ml_adapters/src/ml_adapters/authority.py)
on a private workspace. Supply the root, active model, policy and completed
run from the same reviewed generation. Keep operation IDs unique across
the workspace. Obtain the reviewer alias and UTC expiry independently.

```python
from ml_adapters import authority
from ml_delivery.releases import promote_run, proposed_change, rollback

authority.enroll(root, model.model_id)
request = proposed_change(root, model, "compare-1", run_id)
```

Check every field against the independent record. Stop if any field differs.
After review, the operator records the decision. The executing caller supplies
the verified reviewer alias.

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
