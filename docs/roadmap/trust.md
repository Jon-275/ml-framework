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
  cannot establish that a recipient is approved. Commands inherit the scheduler
  environment. Use a secret-free process for commands. Never combine command
  notifiers with a token-bearing webhook in the same process.
- [Artifact loading](../../packages/ml_adapters/src/ml_adapters/artifacts.py) checks the
  expected digest before deserialization. Independent trust in the producer is essential.
- [Development replay and audit inspection](../comparison.md) answer different questions.
  Neither grants permission to release, export or activate a model.

On December 19, 2026 UTC, the automated security reviewer tested both full profiles
from each build of `f48dd0c`. With a mocked webhook and a synthetic marker in
`ML_DELIVERY_NOTIFY_WEBHOOK_TOKEN`, a local command received that marker in all four
runs. No real secret or external destination was used. Treat isolation as an operator
responsibility until M23b tests a restricted command environment.

For a failed check, stop the affected job, preserve restricted evidence and have the
owner review it before retrying. Keep private paths, raw records, credentials and
tracebacks out of shared tickets. M23b will test enforcement and unauthorized access.

To reproduce safely, use a disposable environment with a synthetic marker as the
only variable. This runs a local Python child and fails if inheritance changes.
Keep this example separate from real webhook settings.

```sh
env -i ML_DELIVERY_NOTIFY_WEBHOOK_TOKEN=sample .venv/bin/python -I - <<'PY'
import sys
from ml_contracts import RetrainingNotice
from ml_delivery.notifiers import CommandNotifier

check = "import os; assert os.environ['ML_DELIVERY_NOTIFY_WEBHOOK_TOKEN'] == 'sample'"
command = CommandNotifier([sys.executable, "-I", "-c", check], timeout_seconds=10)
command.notify(RetrainingNotice(event="completed", job_id="sample", message="OK"))
PY
```
