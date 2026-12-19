# Scheduler and recovery rules

M18a defines what a planner and a worker must preserve before they can be separated.
One local operator controls the workspace. Keep the [job and coordinator locks](../../packages/ml_adapters/src/ml_adapters/control.py)
and the current order of acquisition. The [storage trial](storage.md) measured concurrent
database operations separately from full jobs. A public tick still runs one job at a time.

## Identities and transitions

| Record | Identity | Legal changes |
| --- | --- | --- |
| Schedule | Schedule ID and digest of its complete definition | Register, enable, pause or explicitly replace. An identical registration does nothing. Replacement coalesces waiting work and preserves exhausted failures |
| Occurrence | `occurrence_id` combines the definition digest and UTC due instant | Plan as pending or coalesced. Pending or retryable failed work can become running or be coalesced. A running job can fail, succeed, skip or alert |
| Job attempt | Occurrence ID and attempt number | Insert running when claimed. Finish once. A retry starts another attempt |
| Job ownership | Occurrence ID and workspace lease generation | Increment the counter in the claim transaction. Only the current running generation can renew, checkpoint or publish a result. Check a release write in its transaction |
| Run | Run ID and binding to input, configuration and runtime | Reject another binding. Reuse a reusable success. A new attempt replaces an abandoned one under the coordinator lock. Factory runs can require rebuilding |
| Run attempt | Run ID and attempt number | Only the current running attempt can change the run to succeeded or failed |
| Notice | Stable notice ID and saved payload | Pending can be waiting, claimed or due. Accepted success becomes sent. Accepted failure schedules a retry or becomes dead. Sent and dead are terminal |

[The scheduler](../../packages/ml_delivery/src/ml_delivery/scheduling.py) uses schedule time
to select work and a separate wall clock for leases and retries. Resolve due instants in the
declared zone. Preserve the existing first valid minute and earlier fold rules. Coalesce
missed dates into the latest due occurrence. Leave each rejected schedule’s planning writes
rolled back and report its error.

The terminal occurrence states are `coalesced`, `succeeded`, `skipped_min_samples`,
`skipped_no_data`, `alert` and `failed` with attempts exhausted. Other failures wait
for their backoff. A returned `timeout` or `lease_lost` describes an attempt. Check
the saved occurrence before drawing conclusions about the current owner.

Stopping the foreground loop is cooperative. It checks the switch between jobs.
A stop increments the switch version so an older start request cannot undo it.
Disabling a schedule prevents its selection. Neither action reverses an existing
commit or cancels a remote side effect. Provider callbacks expire with their original
attempt. A checkpoint with no matching active lease raises `LeaseLostError` and
cannot update the retry or completed job. M18b must separate planning from execution
without changing these rules.

## Which sender can record a result?

Under a write lock, check the notice again even if a previous scan selected it.
Require pending state, retry due and no live claim. Save a deadline equal to the
current UTC time plus the positive delivery timeout and 30 seconds. Commit before
calling a receiver. At or after that deadline another sender can take over.

Accept settlement only for the same pending ID, deadline and prior count of settled
sends. A takeover without settlement strictly advances the previous deadline.
A settled failure increments the count. This distinguishes a retry even if its clock
moves backward. Expiry permits takeover. A late response can still settle until
someone replaces its claim. A superseded response changes no field, contributes
no returned delivery failure and cannot stop a batch or mark a notice dead.
A transport error may already have been logged. A timed notifier must return normally
to record success. An abnormal exit in its worker thread leaves a retryable failure
unless the retry budget is exhausted. Direct synchronous calls still propagate
interrupts to the caller.

Backoff starts at 30 seconds and doubles up to one hour. The 50th accepted failure
leaves a dead notice. Job attempts are separate from delivery attempts. Receivers
must deduplicate by notice ID. A timeout or crash after a receiver acts can lead
to another send of the same payload.

## Recover after interruption

| Last known point | Recovery check |
| --- | --- |
| Planning or claim interrupted before commit | Rerun planning. No partial job attempt or counter advance should survive |
| Claim committed, worker disappeared | Wait for expiry, sweep, back off and claim with a higher generation. Refuse the old worker’s writes |
| Output or activation committed, completion missing | Verify the original binding, stored output and active generation. Reconcile prior work before repeating any external effect |
| Job finish interrupted | The transaction commits the outcome and its queued notice together or neither. Check the stored occurrence first |
| Notice claimed, process stopped before settlement | Leave pending. Reclaim after the deadline with the same notice ID |
| Another sender settles while the first is delayed | Keep the successor’s row, including any new retry deadline. A stale scan must respect it |

Stop old writers before upgrading. The control schema stays at version 8. Keep the
previous environment and matching workspace together. Reconcile any external actions
before restoring a backup. A sender running older code can still overwrite a newer claim.

## Check the result

Run the following in the synced checkout with test inputs only.

```sh
uv run --locked python -m pytest -q tests/test_execution_states.py tests/test_automation.py tests/test_job_providers.py packages/ml_contracts/tests/test_retraining_config.py
```

On December 19, 2026 UTC, the automated review reproduced two races on `dd0aedf`.
A delayed failure changed a sent notice back to pending. A stale batch sent a notice
again before its 30-second retry delay elapsed. Nine cases failed before correction.
The [recovery tests](../../tests/test_execution_states.py) compare complete stored rows,
restart workers and exercise both late outcomes against four successor states.
A clock reversal test caught both late outcomes when the attempt check was removed.
Four more tests exposed premature success on an abnormal thread exit and saved
callbacks writing during later attempts. They cover fresh and reused schedulers.

In a separate disposable check, write pending, claimed, delayed, sent and dead examples
with the 0.1.1 scheduler. Reopen with the candidate and poll at 0, 60, 120 and 240 seconds
using the log receiver. With claim expiry at 60 and retry at 120, sent counts were
2, 3, 4 and 4. The dead count remained one. No real destinations were contacted.

Use `ml-delivery --workspace WORKSPACE schedule-status` on the matching local version.
Pending includes claimed and delayed notices. Totals cover all notices. Details include
at most the first 200 unsent records in creation and ID order. Outer attempts and retry
times concern delivery. The nested notice describes the job. For new deliveries, sent means the notifier
returned successfully. Older versions could mark a notice sent after an abnormal
thread exit. Upgrading leaves those records unchanged. Check with the receiver
before retrying an uncertain delivery.
