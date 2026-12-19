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

## Plan work separately

Use `Scheduler.plan` when a local operator needs to inspect due work
before a worker starts it. Planning updates `control.sqlite`. It
advances schedules, coalesces missed dates, sweeps expired leases
across the workspace and records pending notices. It starts no jobs
and sends no notices. A storage error stops planning. For an invalid
definition, use `schedule-add --replace` with a corrected definition.
An unchanged digest leaves the record alone. If the saved configuration
is damaged, stop and restore a consistent trusted copy.

Choose the approved notifier before running a plan. The worker
delivers pending notices for the whole workspace, including other
schedules. The default Python scheduler only logs them and can mark
them sent without reaching the CLI's configured receiver. The example
uses the CLI environment settings. For an approved configuration file,
pass its path instead of `None`. Keep the same settings on a fresh worker.

With a trusted workspace, registered schedules and the usual locked
environment, use the [scheduler API](../../packages/ml_delivery/src/ml_delivery/scheduling.py).

```python
from ml_delivery.notifiers import build_notifier, delivery_timeout, load_notifier_config
from ml_delivery.scheduling import Scheduler

config = load_notifier_config(None)
scheduler = Scheduler(
    workspace,
    notifier=build_notifier(config),
    notify_timeout=delivery_timeout(config),
)
plan = scheduler.plan(at=cutoff, schedule_id=schedule_id)
print(len(plan.items))
```

Use a timezone-aware `cutoff`. Omit `schedule_id` for all enabled
schedules. The ordered candidates include pending and failed occurrences.
Some failures may still be waiting for backoff. Exhausted attempts and
superseded configurations stay in the journal outside the plan.
If a replacement takes effect while an abandoned lease is still live,
the expiry sweep records the failed attempt, coalesces any retryable
work from the retired definition and queues a final notice.
The plan contains no job configuration or lease. Keep it private in
memory. After an interruption, reopen the workspace and plan again.

When ready to deliver pending notices and run eligible jobs, call
`outcomes = scheduler.run_plan(plan)` in the same workspace. A fresh
scheduler can use the plan. Each claim checks the stored definition,
scope, due time, current attempt, enabled state and retry limits inside
one write transaction. A pause committed before the claim wins.
A previous plan cannot spend a later attempt. Inspect `schedule-status`
if a job did not run. An empty list says only that no jobs ran.

The CLI still uses `tick`. It holds both locks across notice retries,
planning, immediate delivery of new planning notices and serial work.
Separate calls release the locks between phases. Their notices remain
in the durable queue for the next delivery pass.

### Check the handoff

Run `devloop tasks verify --task scheduler-planning` in the locked
checkout. The [handoff tests](../../tests/test_scheduler_planning.py)
use disposable workspaces and local callbacks. Two schedules start at
09:00 UTC on January 1, 2026. Run through January 3 at the same hour.
Expect four coalesced occurrences and two successes in occurrence ID
order. A separate historical clustering replay starts with 180 rows.
It reserves 36 and uses the same 144-row snapshot for both paths.
No model activation or external receiver is involved.

On December 19, 2026 UTC, the local engineering review at `356cb63`
passed all 99 focused checks. Both CLI commands matched the split
API on the stored job records and outcomes. Using the same frozen
snapshot and build, both paths matched the manifest and saved result.
A fresh extraction can change the timestamp and manifest digest. A pause
at claim time prevented execution without spending a generation.
Interrupted planning and claim writes rolled back. These results
cover a single host. Shared scheduling and process-loss drills remain
separate work.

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

## Reopen after a worker exits

Reopen the same trusted workspace with the approved notifier settings.
Check `schedule-status`. Reconcile destination receipts by occurrence ID
and notice receipts by notice ID. A pending notice may already have
reached the receiver. Wait for claim expiry and retry eligibility.

Run `devloop tasks verify --task worker-recovery` in the locked Python
3.12 checkout. The [drill](../../tests/test_worker_recovery.py) ends only
its own disposable child process. A local fake accepts a scheduled
outbox job and another accepts notices. Each records calls separately
from unique receipts. There are no external destinations or model changes.

On December 19, 2026 UTC, all 20 cases passed at `883fb40`. One job was
due at 09:00 UTC on January 1, 2026. A process exited before or after
each of five commits. Each case reopened with either the original worker
name or a replacement. The table shows final lease generation and number
of distinct notice receipts in that order.

| Interrupted commit | Before | After |
| --- | --- | --- |
| Claim the occurrence | 1 / 1 | 2 / 2 |
| Record the destination effect | 2 / 2 | 2 / 2 |
| Complete the job and queue its notice | 2 / 2 | 1 / 1 |
| Record the receiver receipt | 1 / 1 | 1 / 1 |
| Settle the delivered notice | 1 / 1 | 1 / 1 |

Each abandoned claim remained running at 899 seconds. At 901 seconds
it had failed with an expiry notice. The retry 120 seconds later
rejected the original generation. An abandoned notice claim remained
unchanged at 34 seconds and was reclaimed at 35 seconds.

A committed destination effect with an unfinished job led to two calls
for one occurrence. A receiver receipt without local settlement led
to two sends of the same notice. Each run ended with one destination
receipt, one successful job attempt and zero pending or dead notices.
A later poll left both databases unchanged. These results depend on
receivers deduplicating requests. They cannot establish exactly-once
remote delivery or recovery after a power failure.
