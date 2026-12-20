# Choose storage by workload

[The local trial](#local-operator-trial) supports retaining SQLite for a single operator.
Keep the evaluation engine independent of database drivers. The shared scheduler
prototype remains an experiment. See the [Mac reference](#mac-reference-for-one-local-job) for the M19d decision.

| Workload | Current implementation | Requirement for a replacement |
| --- | --- | --- |
| Schedule, claim and finish jobs | [Scheduler](../../packages/ml_delivery/src/ml_delivery/scheduling.py) and [control journal](../../packages/ml_adapters/src/ml_adapters/control.py) | One worker owns a generation. A stale worker cannot publish. |
| Release a model | [Registry](../../packages/ml_adapters/src/ml_adapters/registry.py) | Commit the decision, reserved observations and active version together. A retry must return the original receipt. |
| Seal an assessment | [Assessment](../../packages/ml_delivery/src/ml_delivery/assessment.py) | Claim each observation once. Verify the same report after restoring the workspace. |
| Scan historical data and predictions | [DuckDB adapter](../../packages/ml_adapters/src/ml_adapters/duckdb_store.py) | Preserve data types, row counts, time order and historical results within the memory budget. |
| Store model files | [Artifact store](../../packages/ml_adapters/src/ml_adapters/artifacts.py) | Verify bytes before use. Never point a release at an incomplete object. |

## Single-writer decision after the capacity trials

Keep SQLite for local job and release state, DuckDB for analytical data
and the existing artifact files. Keep one local writer and serial job
dispatch. The [capacity protocol](enhancements/capacity.md) found no
reason to replace them on this host. Recheck on a different workload
or host. Shared scheduling requires a separate study.

The [six final trials](enhancements/recovery-final.csv) used 17,379
synthetic accounts per process, the same logistic regression and one
due job. Each column shows the median and minimum–maximum of three
processes. Only the injected faults differed within each pair.

| Measure | Clean | Interrupted |
| --- | ---: | ---: |
| Queue delay, ms | 5.0296 (4.7805–5.9525) | 4.1450 (2.4928–4.3365) |
| Writer wait, ms | 0.0030 (0.0028–0.0030) | 314.8164 (297.9899–317.9328) |
| Verified restore, ms | 309.3841 (309.2917–309.9091) | 307.7595 (300.6174–309.0367) |
| Workflow, ms | 2,278.9916 (2,271.5062–2,574.2558) | 2,597.4505 (2,563.1184–2,605.0503) |
| Process, ms | 2,645.4464 (2,638.2946–3,138.0121) | 2,972.0716 (2,934.4731–2,976.9918) |
| Peak RSS, MiB | 265.2812 (264.9531–265.6406) | 265.4062 (264.5781–269.5469) |

The largest clean queue delay and writer wait were both below the
one-second investigation threshold. Every restore finished within 310 ms,
below ten seconds. Interrupted median workflow time was 2,597 ms,
below twice clean plus 250 ms (4,808 ms). Peak RSS stayed below 270 MiB
against a 1,536 MiB limit. The three pairs describe one local
host. They cannot establish a tail latency or a concurrency limit.

- Queue delay runs from submitting the due plan to first local receiver
  service, including planning and claim. Clean runs used a normal tick.
  The interrupted drill claimed the initial job directly to simulate a
  lost acknowledgement. A shorter measured delay in this arm offers no
  evidence of faster dispatch. The injected 901-second expiry and 120-second
  retry advance only the scheduler clock.
- Writer wait measures `BEGIN IMMEDIATE` after opening the connection.
  A competing transaction met the configured 250 ms busy timeout and
  refused the write in all three interrupted runs. Wall time ranged from
  298 to 318 ms. Budget for measured overhead. After the lock released,
  one retry committed. Simulated allocation failure left no partial rows.
- Restore includes a same-volume copy, file inventory, run and artifact
  verification, attempt inventory, job and notice history, predictions
  and cached replay. Every interrupted run refused stale completion and
  produced one destination receipt from two calls. Clean runs used one
  call. All six matched logical inputs, installed versions, split,
  prediction, scores, decision and occurrence. Each time-bearing receipt
  matched its own restored copy exactly. No generation was lost.
- Workflow covers preparation through verified restore. Process time
  includes interpreter startup and cleanup. All six processes completed
  without an unexpected failure. The receiver was a private local fake.
  Power loss, remote delivery and shared writers remain untested.

### Repeat the six trials

Use Python 3.12.16 on the [declared Mac](enhancements/capacity.md#check-the-host-first).
Source `394c81fe16a0efe58629e6248b50085eb99d1edc` used the local
1.1.0rc1 packages and lock SHA-256
`08458ca000d3b1788acf65138c17c5282fe4f1d01db1827a4e6bdfed3d1b0d77`.
The earlier stage trials used the previous 1.0.0 workspace. Compare
clean and interrupted measurements from this recovery series only.
On December 19, 2026 from 23:59:04 to 23:59:22 UTC, all six launches saw
normal pressure, 6.41–6.52 GiB estimated available RAM, over 199 GiB disk
headroom and one-minute load 4.40–4.48. No preflight holds occurred.

From the locked checkout with the [summary reader](../../examples/capacity_summary.py),
use a fresh destination. The [runner](../../examples/capacity_stages.py)
creates and removes private workspaces and writes a new CSV. Keep other
heavy jobs paused until all six processes finish.

```sh
mkdir -p work/capacity
env -i PATH=/usr/bin:/bin .venv/bin/python -B -m examples.capacity_profiles recovery
env -i PATH=/usr/bin:/bin .venv/bin/python -B -m examples.capacity_stages work/capacity/recovery-3.csv recovery
.venv/bin/python -B -m examples.capacity_summary work/capacity/recovery-3.csv recovery
.venv/bin/python -m pytest -q tests/test_capacity_recovery.py tests/test_recovery_profile.py
```

Expect six successful samples and six summary measures. If a check
fails, preserve the partial CSV, examine the [recovery checks](../../tests/test_capacity_recovery.py)
and repeat on a fresh copy after resolving the cause. Never resume a
real workspace from partial evidence. Follow the [recovery guide](reliability.md).

### Prior recovery evidence

The [original six records](enhancements/recovery.csv) at
`3f2f881812b29654ab7bf3e22e8fe8883b91fc2e` precede the readback
and group precision corrections. They used the same lock and trial
order on December 19, 2026 from 23:42:17 to 23:42:33 UTC. The launches
saw normal pressure, 6.65–6.80 GiB estimated available RAM, over 199 GiB
disk headroom and one-minute load 1.87–2.52. All six completed.

| Measure | Clean | Interrupted |
| --- | ---: | ---: |
| Queue delay, ms | 5.2954 (5.2349–5.5666) | 4.0710 (4.0179–5.1636) |
| Writer wait, ms | 0.0031 (0.0028–0.0032) | 312.4279 (302.8890–315.3926) |
| Verified restore, ms | 289.7713 (284.9365–296.8036) | 289.0289 (287.8227–290.1922) |
| Workflow, ms | 2,170.1905 (2,121.6972–2,171.1292) | 2,461.5250 (2,439.9589–2,491.3380) |
| Process, ms | 2,507.5556 (2,454.5880–2,525.0533) | 2,798.3894 (2,772.1734–2,848.5907) |
| Peak RSS, MiB | 265.2969 (264.7031–265.6719) | 265.2031 (264.9844–265.6719) |

The [second series](enhancements/recovery-corrected.csv) at
`b390ff422ae35da7ed1ae5038173f643bcc19c35` followed the readback and
group precision corrections. It preceded the final changes to the release
transaction, plan checks and inventory writes.
The first preflight and two rechecks held on memory pressure level 2.
Estimated available memory was 5.51, 5.23 and 5.41 GiB. No trial started
under pressure. On December 19, 2026 from 23:50:18 to 23:50:37 UTC,
all six launches saw normal pressure, 5.59–5.93 GiB estimated available
RAM, over 199 GiB disk headroom and one-minute load 5.74–6.00.

| Measure | Clean | Interrupted |
| --- | ---: | ---: |
| Queue delay, ms | 5.9547 (5.4239–6.2547) | 2.9477 (2.8043–4.2677) |
| Writer wait, ms | 0.0032 (0.0032–0.0041) | 317.2439 (316.6360–320.1561) |
| Verified restore, ms | 331.2258 (317.4585–344.2107) | 317.5266 (316.4099–335.7265) |
| Workflow, ms | 2,373.0788 (2,343.6477–2,780.8846) | 2,713.5482 (2,673.8735–2,876.9487) |
| Process, ms | 2,763.8915 (2,726.6973–3,451.9775) | 3,095.7301 (3,055.0317–3,283.5158) |
| Peak RSS, MiB | 266.0781 (265.8906–266.1875) | 266.6719 (265.1562–267.1406) |

Each revision produced a distinct runtime binding. The recorded
distribution inventory, predictions, comparison results and occurrence
ID matched across revisions. Every receipt matched its own restored
generation. The local storage recommendation remains unchanged. Host
conditions varied, so these series cannot isolate a timing effect of the
corrections.

## Trace a saved experiment

Start with a successful run. Check it against independently retained
inputs before using a saved score. M19a covers one built-in binary
classifier under the [local trust policy](trust.md). Keep the
[execution rules](execution.md) for locks, attempts and releases.

### Keep the identities together

The application owns the experiment ID. Record which workspace, run
ID, successful attempt, input binding and result digest belong to it.
Keep that record outside the working copy. One experiment may compare
several runs. A model version alone cannot identify a run.

| Owner | Keep for each retained run | What can change |
| --- | --- | --- |
| Data steward | Full snapshot manifest, source and preparation versions, dataset contract, Parquet bytes and logical digest | A source table or file can change. Freeze a correction under a new snapshot ID |
| Model owner | Original model contract and policy, split and panel identities, candidate and baseline bytes, evaluations and decision | A new model or policy changes the binding. Use a new run ID |
| Runtime owner | Reviewed source or build, environment inventory, interpreter, lock file, registered providers and runtime fingerprint | A later installation can resolve different code even under the same model name |
| Operator | Consistent workspace copy, run and attempt records, complete prediction set, receipts, claims and seals | Current run state, lease generation and active model pointer can advance |
| Application owner | Experiment mapping, authorized readers, retention terms, downstream references and holds | A later comparison can refer to different runs. Keep each earlier mapping |

Keep referenced bytes and receipts unchanged. A content address detects
a mismatch. It cannot establish who produced the content. Preserve shared
files while any run, comparison, release, rollback, backup or hold needs
them. Owners must authorize disposal and account for downstream copies.
Never remove claims or seals to reuse evidence.

### Retain the training environment

In the development checkout, a successful classification, regression, clustering
or forecasting attempt writes a [dependency inventory](../../packages/ml_adapters/src/ml_adapters/run_inventory.py)
to `run_inventories` in the same transaction as the result. Keep the environment
fixed throughout training. Each record binds the run ID, attempt, input binding
and result digest to sorted distribution names and versions, interpreter, OS
and architecture. Keep this information private with the workspace.

If the operator independently verified the installation against a lock, wrap
the training call in `with reviewed_lock(sha256):` from
`ml_adapters.run_inventory`. Supply the reviewed lock's lowercase SHA-256.
Otherwise its identity stays unknown. A cache hit retains the original record.
Older successes without a record remain unknown. Never backfill them from
today's environment.

An empty inventory, duplicate normalized name, missing field or unrecognized
version prevents completion. Preserve the failed attempt, restore the reviewed
installation and retry. A changed runtime binding needs a new run ID.
To rehearse this with disposable metadata and no downloads, run
`.venv/bin/python -m pytest -q tests/test_run_inventory.py tests/test_inventory_metadata.py`.
Expect cache reuse and a separate fresh fit with matching predictions despite
three changed versions and one additional distribution.

### Inspect a consistent copy

Stop writers. Restore a complete generation to a private, isolated
directory with its matching environment. Use a copy even for inspection.
Opening a journal can run migrations and opening an adapter can create
tables. Never open an unknown serialized model to find out what it is.

1. In [control.sqlite](../../packages/ml_adapters/src/ml_adapters/control.py),
   match the run ID to the current successful attempt and saved result.
   Compare the result digest with the independently retained record.
   Files or rows can exist before the attempt succeeds.
2. Rebuild the [binary run binding](../../packages/ml_delivery/src/ml_delivery/runner.py)
   from the digests of the original model, policy, snapshot manifest
   and runtime. The canonical keys are `model`, `policy`, `snapshot`
   and `runtime`. Use the owning runner for other task types.
   The runtime fingerprint includes four packages' Python source files,
   the interpreter version, selected library versions and registered
   algorithms. It cannot recover a Git commit or a full environment.
3. Use [SnapshotStore.load](../../packages/ml_adapters/src/ml_adapters/snapshots.py)
   to check the declared ID, file bytes and logical rows. Match the
   reference, schema, manifest and split to the receipt. Keep missing
   historical controls unknown.
4. Use [ArtifactStore.verify](../../packages/ml_adapters/src/ml_adapters/artifacts.py)
   to check both joblib files by digest without loading either object.
   Match each role, run, model, policy, panel and artifact to its evaluation.
   Check both evaluation digests and artifact references in the decision.
5. In the [binary prediction tables](../../packages/ml_adapters/src/ml_adapters/predictions.py)
   in `analytics.duckdb`, use the full model ID, model version and run ID.
   Compare the `prediction_sets` count and digest with the result.
   Independently check `prediction_rows` for the complete key set, count
   and recomputed digest. Reading predictions alone skips the set header.
   Join probabilities to validation keys only when checking the reported
   score. The stored batch also includes training and reserved rows.

If a link is missing, mark it unknown and withhold the result. On a
mismatch, preserve the conflicting copy and restore a trusted generation.
SQLite, DuckDB and files have separate commit points. Reconcile under
the existing locks before retrying. A cached success does not repeat
every inspection above. An unspent factory run can replace its previous
outputs on a fresh attempt. Archive each referenced attempt separately.
A comparison decision alone cannot activate a model.

### Check the trace locally

Run this from a locked checkout. It creates synthetic workspaces in
the test runner's temporary directory and changes only disposable copies
during fault injection. It never opens an operator's workspace.

```sh
uv run --locked python -m pytest -q tests/test_artifact_ownership.py
```

The [trace check](../../tests/test_artifact_ownership.py) uses seed 7,
180 synthetic accounts, logistic regression and ten minimum events.
It interrupts the first attempt after the score commit, retries and
checks a cached replay. Expect two attempts, one success and one
180-row prediction set. Training uses 108 rows, validation 36 and the
audit reserve 36. The validation ROC AUC counts how often a positive
outranks a negative, with half credit for ties. The constant training
prior scores 0.5. No model is loaded during inspection.

On December 19, 2026 UTC, the local engineering review at `b2d0122`
matched the counts above. The candidate score agreed with the
independent calculation within 1e−12. All six altered copies failed
inspection. They changed the set header, one probability, the candidate
run ID, the validation score, the baseline file or the run binding.
The original passed after each failure. A changed source file and a
simulated package version change each changed the runtime fingerprint.
Run `devloop tasks verify --task artifact-ownership` for all 57 checks.
This test establishes local traceability for this example. It does
not prove source authenticity, shared scheduling or migration safety.

## Two simultaneous writers

On one macOS arm64 host, open two connections to a disposable database. Use the project
SQLite connection settings with a 250 ms busy timeout, a DuckDB file with two connections
in one Python process, or two PostgreSQL sessions with a 250 ms lock timeout. PostgreSQL
ran in an isolated Rancher Desktop container with no published ports or persistent data.

Create the fixture and commit it before starting either writer.

```sql
CREATE TABLE leases (id INTEGER PRIMARY KEY, generation INTEGER NOT NULL);
INSERT INTO leases VALUES (1, 1), (2, 1);
```

In A, begin a transaction and run the following statement. Leave it open.

```sql
UPDATE leases SET generation = 2 WHERE id = 1 AND generation = 1;
```

In B, read both rows. Then run the same update for ID 2 and separately for ID 1, committing
each successful statement. Close any failed transaction. Commit A. In B, try setting ID 1
to generation 3 conditional on generation 1. In a fresh transaction set both values to 7
and roll back. Read both rows in ID order.

| System | B updates ID 2 | B updates ID 1 | Final generations |
| --- | --- | --- | --- |
| SQLite 3.53.1, write-ahead log | Lock timeout | Lock timeout | 2, 1 |
| DuckDB 1.5.6 | Committed | Update conflict | 2, 2 |
| PostgreSQL 17.12 | Committed | Lock timeout | 2, 2 |

All three readers initially saw 1, 1. All three rejected the stale update and preserved the
committed values after rollback. In a separate check, leave an idle writable connection
open after creating the same fixture. Open a second writer in a new Python process and
update ID 2. SQLite accepted the commit. DuckDB refused the file lock. Keep analytical
writes under a single owner until a different arrangement passes this test.

## Local operator trial

The first deployment is one local operator. Retain SQLite for control and claims,
DuckDB for analytical tables and the current artifact files. A local database service
adds setup and recovery work with no measured advantage here. Keep shared scheduling
experimental. No production data moved and no driver was added to the engine.

On December 19, 2026 UTC, the automated architecture trial at `8fe4302` used Python
3.12.16 on macOS arm64. The [measurements](control-trials.csv) compare native SQLite
3.53.1 with PostgreSQL 17.12 in Rancher Desktop using psycopg 3.3.10, a loopback port,
an ephemeral volume and fsync enabled. This compares two installation choices. The
virtual machine and network contribute to PostgreSQL time.

| Store | Workers | Claim p95, ms | Queue p95, ms | Lock statements p95, ms | Jobs per second |
| --- | ---: | ---: | ---: | ---: | ---: |
| SQLite | 1 | 0.78 | 124.80 | <0.01 | 722.8 |
| PostgreSQL | 1 | 2.93 | 380.98 | 0.89 | 238.2 |
| SQLite | 2 | 0.85 | 95.62 | <0.01 | 919.4 |
| PostgreSQL | 2 | 3.73 | 226.76 | 1.12 | 397.5 |
| SQLite | 8 | 10.84 | 105.26 | 9.34 | 844.9 |
| PostgreSQL | 8 | 32.07 | 207.19 | 28.69 | 424.0 |

Each cell is the median of three runs. Alternate which store runs first. For each
worker count, distribute 96 independent daily SLA jobs by index modulo worker count.
Release all threads together. Call `Scheduler._claim` and `_finish` for every assigned
job, storing its index and a pending notice. Exclude planning, job execution, delivery
and the outer host lock. No timed job required an application retry.

Use the normal SQLite connection per transaction. For the PostgreSQL trial give each
thread a persistent session. Copy the five tables below, widen generations to bigint,
use a transaction with a locking occurrence read (`FOR UPDATE`) and translate notice
inserts to `ON CONFLICT DO NOTHING`. Keep the counter update and attempt insert in
the claim transaction. No other scheduler paths are qualified for this adapter.

- Measure queue time from the common start until entering the claim. Measure claim time
  through commit. Compute inclusive p95 over 96 jobs. Divide 96 by time to final finish.
- Time SQLite’s immediate begin, or sum PostgreSQL’s locking read and counter update.
  These durations include statement execution and transport. They bound the wait in
  those statements. The PostgreSQL counter update alone reached 27.93 ms at eight
  workers. All claimants update the same row. Changing stores leaves that bottleneck.
- For a separate fourth run, execute 100 comparisons of the synthetic example between
  claiming and finishing the first job. Verify each digest. One-worker throughput fell
  to 501.7 and 191.9 jobs per second respectively. These timings describe the fixture
  and host load only. The combined Python process peaked at 142.7 MiB. Docker reported
  61.21 MiB for the server at the end. These are different measurements.
- Separately call the public SQLite `tick` with a local stub returning success for
  each job. The three 96-job runs took 478, 484 and 504 ms rounded. Hold one job
  open and start seven more workers on its workspace. All seven received a busy
  error. The first job succeeded and the next tick found no repeats.

## Fault and recovery checks

After each of the 24 trials, have all workers contest one more job. Exactly one
won each time. Stop renewing its lease, advance the test clock 901 seconds, sweep
and retry at 1,000 seconds. The new generation was larger. The old fence and stale
finish both failed. The replacement finished once. On a final job, interrupt before
commit, then immediately after commit. The first interruption left it running.
The second left it succeeded and closed to another claim. Every trial finished with
98 distinct results, 98 successful attempts and 99 notices including the expired lease.

For the six regular eight-worker runs, compare every row in schedules, scheduler state,
occurrences, attempts and notices across the copy. Restoring these tables to a local
database and checking integrity took 3.83–5.29 ms. Reopen with the scheduler and confirm
no new claim. The three PostgreSQL dumps restored into fresh databases in 59.78–63.80 ms
including row comparison. Separately, copy a quiescent SQLite workspace with a sealed
example. Inspect the original digest and check zero repeats in the restored workspace.
Copy and checks took 6.76–7.88 ms. These small synthetic trials leave full migration,
live worker loss and active model recovery for M19c and M24.

## Mac reference for one local job

Choose a store by the work it must do. On December 19, 2026 UTC, the owner
chose workload and machine comparisons in place of universal timing and
cost limits. For one local operator, keep SQLite for journal transactions,
DuckDB for scans under one writer, and verified files for artifacts.
This requires no separate database service. The [control trials](#local-operator-trial)
showed no local advantage from running a PostgreSQL server. Cross-host
scheduling remains experimental because the host locks still matter.

The [12 measurements](workloads.csv) cover one synthetic logistic regression
job at four sizes. The reference machine was an Apple M5 Pro with 15 CPU
cores and 24 GiB of memory, macOS 26.7.3 arm64, Python 3.12.16. Each line
below shows the median of three fresh processes in milliseconds and
the largest peak resident memory in MiB. The machine also ran other work.

| Rows | Prepare | First run | Retry | Copy | Verify copy | Restored retry | Peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,311 | 74.2 | 240.6 | 39.4 | 1.8 | 1.2 | 39.0 | 238.92 |
| 1,500 | 81.5 | 246.3 | 41.7 | 1.9 | 1.3 | 41.3 | 239.03 |
| 8,800 | 306.8 | 449.8 | 127.5 | 2.1 | 1.6 | 146.3 | 255.70 |
| 17,379 | 553.6 | 667.3 | 226.1 | 2.1 | 2.3 | 242.8 | 269.36 |

Only the row counts match [public inputs](public-inputs.md) and the demo.
Every sample used two numeric predictors and one text predictor with three
levels, seed 7 and one writer. Preparation generates the data and freezes
CSV and DuckDB snapshots. The first run includes fitting, scoring and
storage. Retry checks saved outputs. Copy uses an idle workspace on the
same volume. Verification compares every copied file with a retained
size and SHA-256. Every restored retry returned its original receipt.
Each journal recorded one successful attempt and no model was activated.

These timings exclude interpreter startup, imports, setup between stages,
initial file inventory and cleanup. Peak memory covers the process through
readback, including imports. Workspace bytes are logical file lengths.
Copy time can reflect filesystem caching and cloning. Three runs cannot
estimate tail latency reliably. No full backup, live outage or migration
time can be inferred from this exercise.

### Repeat the measurement

Use the locked Python 3.12 checkout on macOS or Linux. This command creates
and removes a private synthetic workspace and prints one aggregate CSV
sample. The arguments are row count and repetition number.

```sh
env -i PATH=/usr/bin:/bin .venv/bin/python -BI examples/local_workloads.py 8800 1
devloop tasks verify --task local-workloads
```

For the table, run repetitions 1 through 3, visiting the four sizes in
ascending order within each repetition. The [client](../../examples/local_workloads.py)
and [tests](../../tests/test_local_workloads.py) at `aac73cf` also support
180 rows for fault checks. A failed trial emits no measurement. Check
the locked environment and available disk, then run the fault checks
before retrying. Preserve existing workspaces.

### Apply the results to another workload

- **GTM** measures time to rank all eligible accounts for one decision date.
  Record history length, account count, category expansion, scoring and sort time.
- **Finance** measures time to close and reproduce a vintage. Record series,
  horizons, scenarios, revisions and time to reconcile the restored results.
- **Statistics** measures time for a complete comparison. Record independent
  units, repeated observations, resamples, peak memory and output checks.

Record available memory, CPU, storage and competing work on the intended
host. Compare the current serial path with an alternative on identical
inputs. Revisit the decision when measured queueing, memory pressure or
restore time interferes with that workflow, or when independent writers
need to coordinate across hosts. Keep integrity checks mandatory at every
size. The timing table provides planning guidance only.

## Revisit shared scheduling

The scheduler also holds host file locks. Changing the database alone cannot coordinate
workers on different hosts. Compare complete operations before choosing a driver or schema.

1. Identify the workflow and host. Measure concurrent workers, peak jobs per minute,
   p95 claim latency, recovery time and operating cost for that consumer.
2. Run the current local implementation and a PostgreSQL prototype at one, two and eight
   workers. Measure queue wait, lock wait, throughput, retries, memory and restore time.
   Include independent jobs, a contested job and a slow assessment. Separate database
   wait from work serialized by the scheduler.
3. Force worker loss, stale generation writes, duplicate requests and interruption before
   and after commit. Require zero duplicate claims, lost committed decisions, stale
   activations or differences in historical reports. Test backup and rollback in isolation.
4. Choose by deployment. Retain a simple local path if it meets the workload. For shared
   workers, require a measured improvement or a documented unmet local requirement, plus
   a tested replacement for host locks. Keep existing readers until migration and restore
   pass M19c. Record rejected options, cost and the trigger to revisit the decision.

## Check a completed binary run

Use this private reader on a trusted, stopped, checkpointed copy only.
Never point it at a live journal. SQLite immutable mode assumes the
database cannot change. If a WAL, shared-memory file or rollback
journal is present, obtain a complete checkpointed backup. Preserve
all files in the original generation.

From the locked Python 3.12 checkout run the
[disposable checks](../../tests/test_run_evidence.py).

```sh
devloop tasks verify --task inspect-binary-run
```

For an authorized copy, give the [reader](../../packages/ml_delivery/src/ml_delivery/run_evidence.py)
the original run ID, attempt number, binding and result digest retained
independently at completion. Keep returned records private.

```python
from ml_delivery.run_evidence import Receipt, inspect_run

receipt = Receipt(run_id, attempt, binding, result_digest)
saved = inspect_run(copy_root, receipt)
```

The journal lookup checks the latest successful attempt is current and
finished. The reader reconstructs the binding with the saved runtime,
checks both evaluations against the decision and verifies candidate and
baseline bytes without loading either model. On failure, preserve the copy
and restore a complete trusted generation. Never reuse an earlier attempt
to replace a missing one.

On December 19, 2026 UTC, the check at `0e5b4f6` read a disposable run
produced by the Python sources at `v0.1.1` (`fee19d2`) using the current
locked environment. The original reader recorded 180 predictions on
108 training, 36 validation and 36 reserved rows. Both inspections
reproduced the receipt and left file hashes unchanged. That release
used journal version 8. A separate version 1 fixture checked the older
two-table layout against a full scan. Two competing completions of
one attempt produced one winner. Missing attempt detail or an aborted
update rolled back the run record.

The reader checks stored links and files. It cannot authenticate the
producer, recompute scores or authorize activation. Follow the
[full trace](#inspect-a-consistent-copy) to check inputs and predictions.

At `064eb35`, 11 cases passed. A newer attempt, closed detail or missing
detail prevented both success and failure writes. A blank finish time or
a success carrying an error prevented readback. The prior release
receipt still matched without changing the archived files.

## Rehearse an upgrade and restore

Stop writers and keep the original environment with its complete backup.
Reconcile any external actions first. Restrict access to backups and
failed copies because old failures can contain private text. Restore
into a fresh directory. Never lower a live database's version stamp.

From the locked Python 3.12 checkout, run the
[disposable drill](../../tests/test_store_migration.py). It creates a
synthetic non-draft comparison, an active pointer and a sealed example
inside a temporary directory.

```sh
devloop tasks verify --task migrate-local-store
```

On December 19, 2026 UTC, both tests at `3e1a9f7` passed. The fixture
constructs the version 4 journal layout from the synthetic workspace.
An interruption during version 6 error redaction left version 5 and
the original test message. A second interruption after creating the
notice table left version 6, with neither the table nor its index.
The error text was withheld and the fixed interruption label survived.

Two openings after recovery produced the same version 8 SQL dump as
an uninterrupted upgrade. Both snapshot manifests, their files, all
12 observation claims, the sealed result, release, event and active
generation matched the starting inventory. Substituting one manifest,
one claim or one generation changed the comparison. A fresh restore
matched the original files and version 4 records before readback.

### Verify the previous reader

In a separate rehearsal, the Python sources from `v0.1.1` (`fee19d2`)
created a 220-row synthetic regression example and sealed the 12-row
assessment in the locked environment. That release already used schema
8. The current journal opened a copy twice. We restored the untouched
15-file backup separately and used the original source to read the
manifest, claims, sealed result, active generation 1, release and events.
All matched. This checks compatibility with the earlier source. The
constructed version 4 fixture above checks actual schema changes.

Keep the interrupted copy if any comparison fails. Restore the matching
backup, verify with the prior reader and account for all operations since
the backup before resuming. These checks cover a stopped local workspace.
They do not qualify live backups, power loss, remote recovery or secure
erasure of historical errors.
