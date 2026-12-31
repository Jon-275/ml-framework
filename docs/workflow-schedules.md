# Operate a private daily workflow

The local worker can submit a daily fit and evaluation against **one frozen input
revision**. It never promotes the result. If the source changes, stop the old
series, review the replacement design and explicitly register a new series.
Validate and preview remain read-only. Neither starts a worker or schedules a job.

Use [the renewal example](workflow.md) to prepare synthetic data from a source
checkout. The [schedule fixture](../tests/fixtures/workflow/schedule.yaml)
belongs beside the example CSV in an unused project directory. Check that the
cutoff and totals describe the exact revision you intend to repeat. The fixture
runs at 06:00 Los Angeles time. During a clock change, the worker takes the earlier
repeated time or the first valid minute after a gap.

## Grant only the intended workspace

Use one trusted local operator account and a private absolute workspace path.
The operator sets `ML_WORKFLOW_SCHEDULE_WORKSPACE` to that exact path for the
registration, worker and schedule control processes. This is a process opt-in.
Anyone controlling the same account can change its environment. Keep access to
the account and files restricted. A YAML file cannot grant permission. Removing
the variable pauses dispatch in new processes and leaves the registration intact.

The following examples assume an absolute private workspace in `$private` and
the reviewed file at `$design`. Run registration only when you want repeated work.

```sh
ML_WORKFLOW_SCHEDULE_WORKSPACE="$private" .venv/bin/ml-delivery --workspace "$private" workflow schedule "$design" --request-id daily01
```

Save the returned schedule ID. After losing a reply, query the original request
ID. Use a different request ID for each action. If a request is ambiguous, look
up its specific schedule, job or run ID.

```sh
ML_WORKFLOW_SCHEDULE_WORKSPACE="$private" .venv/bin/ml-delivery --workspace "$private" workflow status --request-id daily01
```

## Check dispatch and completion separately

Keep a supervised `workflow worker` process running with the same workspace and
grant. Registration never starts a host service. A worker with `--once` checks
the schedule and processes at most one queued job. If the worker is 60 seconds
late or more, the occurrence counts as missed. At an on-time check, an earlier
unfinished job counts as overlap. The worker skips both cases. Check the next
due time and `missed` and `overlap` counts after a restart. If a frozen input or
runtime fails verification, restore the approved environment before retrying.

```sh
ML_WORKFLOW_SCHEDULE_WORKSPACE="$private" .venv/bin/ml-delivery --workspace "$private" workflow status --schedule-id "$series"
.venv/bin/ml-delivery --workspace "$private" workflow status --job-id "$job"
```

Use the registration's ID for `$series` and the status field `last_job_id` for
`$job` once present. An accepted occurrence means the worker queued a job. Check
the job and verify the resulting run before relying on any evidence.

## Stop future submissions

```sh
ML_WORKFLOW_SCHEDULE_WORKSPACE="$private" .venv/bin/ml-delivery --workspace "$private" workflow stop-schedule --schedule-id "$series" --request-id stop02
```

Confirm `stopped`, the effective UTC time, last accepted occurrence and skipped
count. Repeating the same stop after losing the response returns the same record.
Already accepted jobs keep their links and can still run. To cancel one, use
`workflow cancel --job-id "$job" --request-id cancel03` in its workspace.

## Keep chat submissions separate

A job submitted by a restricted broker keeps an opaque reference to the grant.
An ordinary CLI worker cannot claim it. The operator must run a worker with
the approved broker, for example `session.worker(once=True, broker=broker)`.
The broker must still authorize the original project, source, configuration,
request, audience and purpose at pickup and through execution. If authorization
has expired or been withdrawn at pickup, the worker stops. The request stays
at the front of the queue and blocks later jobs. Check its status by job ID.
Restore the original matching approval if it is still valid, or explicitly
cancel the queued job. Restart the worker and check the next job. Never
resubmit a brokered job from the CLI to get around a denied grant.
