# Rehearse local recovery

## Expectations declared before measurement

The M24a operator for this synthetic rehearsal is the executing Codex
session. It owns the private copies, reconciles the results and withholds
a measurement on an integrity failure. A deployment owner still needs
to approve a production workload, recovery policy and support hours.

Use one local operator, one writer at a time and the same volume on an
Apple M5 Pro with 15 CPU cores and 24 GiB, macOS 26.7.3, arm64, Python
3.12.16. Run the [binary workflow](storage.md) with seed 7, two numeric
features and one three-level category at 1,311, 8,800 and 17,379 rows.
Add a scheduled job with a private destination. Only the sizes match
the public inputs. Shared scheduling needs its own test.

For each size, run 20 pairs in fresh processes. Alternate which member
goes first. Compare the inclusive 95th percentile of elapsed times and
maximum process RSS with the clean member of the same size. A p95 based
on 20 observations describes this run and gives little information about
rare delays. Retain every valid observation and investigate exceptions.

| Measure | Expectation for this exercise |
| --- | --- |
| Runtime | Allow for one 250 ms lock wait and local retry work above clean p95. Investigate extra training or repeated delivery. |
| Peak memory | Expect a similar peak to the clean job. Investigate a second copy of the training set in memory or growth with retries. |
| Writer wait | A held lock should exhaust the 250 ms busy timeout. Release the lock and expect the next transaction to commit. |
| Data loss | Lose zero committed records. No partial write or stale completion may survive. Two calls after a lost acknowledgement must leave one destination receipt. |
| Restore | Expect one complete same-volume copy and verification in the same order of time as the clean restore. Require exact inventory, run, artifact, prediction and job readback before resuming. |

Use these expectations to investigate differences. They impose no speed
or memory cutoff. Repeat the comparison when the dataset, feature width,
algorithm, storage, concurrency or host changes. Set the actual delivery
window and acceptable outage with the consumer before operational use.

## Managed delivery remains disabled

M23c decision on December 19, 2026 UTC by the local review operator.
The assessed environment was the locked development checkout on this
Mac. No managed operator, target environment or tenant was authorized.

| Required owner and evidence | Finding |
| --- | --- |
| Release owner verifies signed inputs and trusted producers | Local digests detect changes. No signature verification or managed trust root was qualified. |
| Security owner authenticates readers and separates tenants | The [local rehearsal](../../packages/ml_delivery/src/ml_delivery/staging.py) isolates simulated destinations. Its role labels cannot authenticate users. |
| Service owner sets resource quotas and monitors abuse | No service quota or shared scheduler was qualified. A local timing sample cannot establish capacity for tenants. |
| Data steward enforces tenant retention and disposal | Local access deadlines preserve claims. Managed deletion, backups and legal holds remain untested. |
| Incident owner proves revocation, external readback and restoration | Local approvals and a private receiver exercise recovery. No remote destination or response team was verified. |

At `e1fe769` the installed metadata for all five distributions exposed two
commands, `ml-contracts` and `ml-delivery`. With an absent temporary
workspace, `ml-delivery --workspace PATH` followed by `serve`, `deploy`
or `managed` returned 2 in all three cases and created no workspace.
The 22 [local delivery tests](../../tests/test_m4_delivery_recovery.py)
passed. These checks describe the supplied entry points. Python extensions,
configured notifications and external jobs can still contact other systems.
Keep them disabled during this rehearsal. A future managed proposal needs
named owners, a controlled target and fresh evidence for each row above.

## Repeat and recover

From a synced checkout, use a private local terminal. The following command
runs one interrupted trial. The inputs are row count, pair number and
mode (0 for clean or 1 for interrupted).

```sh
env -i PATH=/usr/bin:/bin .venv/bin/python -B -m examples.recovery_profile 1311 1 1
devloop tasks verify --task recovery-profile
```

For each pair from 1 through 20, visit the three sizes in ascending order.
Run the clean member first for odd pairs and second for even pairs. Launch
a fresh interpreter each time. Save each complete output line in that order.
A failed check withholds the row and removes the temporary directory.
Run `uv run --locked python -m pytest -x tests/test_recovery_profile.py`
in a private terminal. Inspect the failing check, correct the cause and
repeat the failed case before reporting a complete comparison.

The [client](../../examples/recovery_profile.py) uses a new temporary
directory. It simulates SQLite allocation failure with a page limit and
a bounded write. The waiting transaction must return busy, then commit
after the lock releases. A private receiver commits an effect before the
first worker disappears without acknowledging it. The simulated clock
advances 901 seconds for lease expiry and 120 for retry. The original
worker must lose both write and completion rights. The replacement repeats
the same ID. Only one effect survives.

If this happens in a real workspace, stop scheduling and preserve the
failed generation. Free space or resolve the writer conflict. Reconcile
destination receipts by occurrence ID before replay. Restore a complete
checkpointed copy in isolation. Check the retained file inventory,
original run, both artifacts, prediction count and digest, active pointer,
job and receiver. Resume only after the operator reconciles every difference.
Never combine restored files with a live generation.

## Mac results

On December 19, 2026 UTC the rehearsal operator ran all 120 trials on
the declared Mac. The [raw records](recovery.csv) retain all 20 matched
pairs per size. Each time column reports inclusive p95 in milliseconds.
Memory is the maximum process RSS in MiB.

| Rows | Mode | Elapsed | Peak RSS | Writer wait | Restore |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,311 | Clean | 935.4 | 241.6 | 0.0 | 67.4 |
| 1,311 | Interrupted | 1249.1 | 242.4 | 326.8 | 69.3 |
| 8,800 | Clean | 1666.9 | 258.0 | 0.0 | 190.5 |
| 8,800 | Interrupted | 1967.3 | 258.4 | 331.4 | 191.7 |
| 17,379 | Clean | 2486.3 | 271.6 | 0.0 | 326.2 |
| 17,379 | Interrupted | 2658.4 | 270.4 | 324.2 | 318.0 |

Elapsed time starts before data preparation and ends after the last
readback. It includes fitting, scheduling, the fault sequence when
applicable, inventory, copy and verification. It excludes imports,
interpreter startup and cleanup. RSS includes imports. Restore runs
from the start of copying through inventory comparison, inspection of
the receipt and artifacts, independent prediction and job checks, and
a cached retry. Clean trials have no deliberate lock wait.

- The difference between runtime percentiles ranged from 172.1 to
  313.6 ms. Percentiles can come from different pairs. The median elapsed
  time rose by 313 to 340 ms across the three sizes.
- Interrupted peak RSS differed from clean peak by at most 1.2 MiB
  after rounding. Restore p95 differed by at most 8.1 ms. There was
  one successful training attempt in every copy.
- The 60 blocked statements returned busy after 289.826 to 332.601 ms.
  Five additional waits on an empty disposable database confirmed a
  250 ms busy setting and 310.949 to 328.038 ms elapsed. Each next write
  succeeded after release. Allow for observed wall time when planning.
- All 60 interrupted trials returned a full-database error, kept the
  earlier row, rolled back the partial change and committed a retry.
  Each rejected the stale worker. The receiver recorded 120 calls for
  60 unique effects. All 60 clean trials recorded one call and one effect.
  No checked commit was lost. No model was activated.

The measurements used the client saved at `c615801` with framework base
`e1fe769`. Later changes check the complete activation sequence and
verify scheduled attempts and delivered notices in the restored copy.
Those additional checks were outside the timing sample. The [automated checks](../../tests/test_recovery_profile.py) test
the combined code and reconcile the table. Repeat the timing study on
the exact candidate for M24c. These figures provide a local planning
reference. They leave physical disk exhaustion, power loss, host
replacement, remote delivery and the release operating agreement open.
