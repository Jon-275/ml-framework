# Who can use a local workspace

M23a defines the local operating policy. Assign one trusted operator to a private
workspace on a controlled host. Separate each consumer’s files, credentials and
backups. Anyone who can replace the workspace, executable code or environment can
change what the operator sees. The framework provides no tenant boundary.

## Before accepting a handoff

Use the following restrictions even when a file passes validation. The retention owner
sets the authorized purpose, readers, retention period and disposal procedure before
import. Stop if these are missing. The examples use synthetic data.

| Handoff | Approved use and readers | Reject or quarantine | Retention owner |
| --- | --- | --- | --- |
| Data steward supplies source tables, mappings and historical revisions | Authorized analyst reads pseudonymous keys, dates, values and outcomes from an approved snapshot | Unapproved paths or queries, unrelated personal fields, late corrections silently replacing earlier facts | Data steward, including caches and snapshots |
| Maintainer supplies Python wheels, job providers and container images | Operator installs reviewed versions in an isolated environment. Treat imports, entry points and builds as executable code | Unknown origin, unexpected or conflicting providers, writable shared environments | Release owner keeps sources, lock, package identities and runtime receipts |
| Operator supplies CLI arguments, job definitions and notifier settings | Operator uses reviewed paths, commands and destinations. Keep tokens in the designated environment variable | Shell fragments from data, credentials in arguments, URLs or logs, unapproved endpoints and inherited secrets in command environments | Operator controls config, secret rotation, logs and queued notices |
| Training worker supplies model bytes and metadata | Trusted runtime loads only its own verified artifacts. Reviewers may inspect metadata without loading the model | Downloaded or cross-workspace joblib files, even with a matching digest. Deserialization can execute code | Model owner keeps the model with its inputs and runtime record |
| Scheduler and release operator supply databases, claims and backups | Authorized operator restores one consistent generation in isolation. Auditor checks receipts read-only | Mixed generations, editable shared state, missing claims, reuse of sealed outcomes | Workspace operator retains databases, artifacts, plans and receipts together |
| Analyst supplies reports, score exports and diagnostics | Authorized reviewer reads approved fields, group counts, exclusions and blockers | External sharing of identifiers, small groups, raw errors or individual scores without review. Treat spreadsheet formulas as executable content | Report owner controls copies, recipients and expiry |

Preserve the source revision for each retained result. Before disposal, check downstream
dependencies and any hold with the responsible owner. Restrict access while resolving
conflicts. Never delete a claim to make a panel available again.

## What the code checks

- [Job discovery](../../packages/ml_delivery/src/ml_delivery/scheduling.py) checks for name
  conflicts. A unique provider still needs review before installation.
- [Notifiers](../../packages/ml_delivery/src/ml_delivery/notifiers.py) take a command as
  arguments and the webhook token from the environment. HTTPS or loopback transport
  cannot establish that a recipient is approved. Command children now start
  with only a fixed search path of `/usr/bin:/bin`. Only absolute executable paths
  are accepted. A relative path fails delivery. The scheduler
  retries up to its [attempt limit](execution.md).
  Use explicit nonsecret arguments. Check commands that relied on the old search
  path, home directory or virtual environment before resuming the scheduler.
  Commands still have the operator’s host privileges. Only run trusted programs.
- [Artifact loading](../../packages/ml_adapters/src/ml_adapters/artifacts.py) checks the
  expected digest before deserialization. Independent trust in the producer is essential.
- [Development replay and audit inspection](../comparison.md) answer different questions.
  Neither grants permission to release, export or activate a model.

On December 19, 2026 UTC, the automated security reviewer tested both full profiles
from each build of `f48dd0c`. With a mocked webhook and a synthetic marker in
`ML_DELIVERY_NOTIFY_WEBHOOK_TOKEN`, a local command received that marker in all four
runs. No real secret or external destination was used. That revision predates M23b.

For a failed check, stop the affected job, preserve restricted evidence and have the
owner review it before retrying. Keep private paths, raw records, credentials and
tracebacks out of shared tickets. The log
notifier records notice fields. Only put approved content in notices. Failures list the type and position of the first 20 failed
receivers and count any others. Count the log as position one, then webhooks
and commands in order. If details were omitted, check all destinations
against the receiver receipts before retrying. Deduplicate retries by notice ID.

To reproduce safely, use a disposable environment with a synthetic marker as the
only variable. This runs a local Python child and fails if the marker reaches it.
Keep this example separate from real webhook settings.

```sh
env -i ML_DELIVERY_NOTIFY_WEBHOOK_TOKEN=sample .venv/bin/python -I - <<'PY'
import sys
from ml_contracts import RetrainingNotice
from ml_delivery.notifiers import CommandNotifier

check = "import os; assert 'ML_DELIVERY_NOTIFY_WEBHOOK_TOKEN' not in os.environ"
command = CommandNotifier([sys.executable, "-I", "-c", check], timeout_seconds=10)
command.notify(RetrainingNotice(event="completed", job_id="sample", message="OK"))
PY
```

## Review a completed binary run

The [local review path](../../packages/ml_delivery/src/ml_delivery/review_access.py)
requires an authenticated reader and a current decision from the operator.
The host and operator provide that control. Anyone with direct file or Python
access can bypass this path. Keep the working directory private.

1. Stop writers, checkpoint the database and copy the complete generation
   to a new private directory. Use its canonical absolute path. Keep the
   original receipt separately, including the attempt, binding and digest.
2. Build a `Request` from the copy, reader, purpose, action and receipt. Get
   the independent `Grant` from the operator. Never construct the grant from
   an incoming request. Inspection and export require separate permissions.
3. Call `review(grant, request, now)` with the current UTC time. The result
   contains only training, validation and reserved row counts. Both files
   must verify. No estimator loads and no scores are recomputed. Any further
   sharing or activation requires a separate decision.
4. Withhold the grant when permission ends. Either deadline stops access.
   Keep all receipts, artifacts and claims together until approved disposal.
   On a mismatch, preserve the failed copy and restore a complete backup.

Artifact reads and duplicate saves refuse a linked file or special device.
A concurrent publication briefly has two names. Retry after it finishes.
If an interruption leaves two names, stop and recover from a complete
verified copy. Never remove a link from the evidence to force acceptance.

On December 19, 2026 UTC `devloop tasks verify --task review-access` at
`7f4e596` passed the [M23b checks](../../tests/test_review_access.py).
The 180-row fixture returned 108 training, 36 validation and 36 reserved
rows without changing retained files. A local child received neither test
marker. Only the mocked webhook received the bearer header. Failed start,
timeout, nonzero exit and a mocked webhook error left one pending notice.
A new worker delivered the same notice ID after the simulated retry delay.

## Review dependency drift on a binary run

Keep dependency names private. An `inspect` or `export` grant still releases
only cohort counts. An authenticated reader needs a separate `inventory`
request and matching `InventoryGrant` from `ml_delivery.review_access` for the same stopped copy, reader,
purpose, receipt and deadlines. Use the
[training inventory procedure](storage.md#retain-the-training-environment)
to retain the original evidence.

1. After training, stop and checkpoint the trusted workspace. Retain the
   digest of `ml_adapters.control.saved_inventory(database, run_id, attempt)`
   with the external receipt when the record exists. The operator supplies
   this value as `attempt_inventory_digest` on the inventory grant.
2. Separately qualify the intended installation against its reviewed lock.
   Within `reviewed_lock(sha256)`, retain `capture_inventory().digest()`
   from `ml_adapters.run_inventory` as `qualified_inventory_digest`. Use
   that independent approval for the grant. Never certify a copy by deriving
   its approval from the copy itself.
3. In the reviewing installation, supply its own verified lock digest via
   `reviewed_lock` when available. Call
   [review_inventory(grant, request, now)](../../packages/ml_delivery/src/ml_delivery/review_access.py)
   using trusted UTC time.

The report separates added and removed packages from changed versions
(name, original, current) and lists other changed fields. A `different`
result requires investigation even when predictions match. Missing historical
evidence is `unknown`. Equal observations without both independent digests
and a known lock are `unqualified`. Only `qualified` clears the environment
check for a new reproducibility claim. Verify prediction parity separately.
No outcome grants activation or reuse.

If pinned evidence is missing or inconsistent, preserve the copy and restore
a complete verified generation. Rehearse with
`.venv/bin/python -m pytest -q tests/test_inventory_review.py` from a synced
checkout. Expect the synthetic matched case to qualify and the changed,
unapproved and damaged cases to withhold qualification.
