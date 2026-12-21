# Restore a stopped workflow workspace

Use one trusted operator account on a local filesystem. Stop workers and writers.
Reconcile active jobs before taking the backup. Keep the matching software and
lock, the entire workspace including hidden files, and the latest recovery
record. Retain the recovery record independently of the archive.

In the original installation, use the absolute workspace path as a Python
`Path`. Run this while the original is stopped, before copying it.

```python
from ml_delivery.workflow_restore import checkpoint

key, digest = checkpoint(workspace)
```

Record the original path, key and digest in the operator’s protected records.
If work resumes, a later backup needs a new checkpoint. Reconcile later jobs,
spent evidence and schedule changes before bringing an older copy online.
Never derive the trusted values from the replacement.

## Authorize a replacement

Keep all writers stopped. Restore the complete, unmodified tree at the original
absolute path. A moved or copied workspace cannot start a fresh request history
over its existing ledger. Use the independently saved key and digest below.
Choose a new absolute `Path` for `approval` in a private operator directory
outside the restored workspace.

```python
from ml_delivery.workflow_restore import authorize_restore

authorize_restore(workspace, expected_key=key, expected_digest=digest, authority=approval)
```

If verification fails, retain the failed copy for diagnosis. Check the original
path, checkpoint, file inventory, permissions and stopped database state. Links
and unresolved database journals block approval. Do not edit the ledger or
replace a model to make verification pass.

Set `ML_WORKFLOW_RESTORE_AUTHORITY` to the absolute approval file path for every
client and worker using this replacement. Restrict access to that file and to
the process environment. The approval binds the replacement directory, ledger
and data directory to the original identity. A later restore needs fresh
authorization. Check status by existing request and job IDs, verify saved runs
and review [registered schedules](workflow-schedules.md) before restarting
workers. Scheduling still requires its own operator grant.
