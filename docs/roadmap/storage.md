# Choose storage by workload

[The local trial](#local-operator-trial) supports retaining SQLite for a single operator.
Keep the evaluation engine independent of database drivers. The shared scheduler
prototype remains an experiment. M19d awaits workload and recovery targets.

| Workload | Current implementation | Requirement for a replacement |
| --- | --- | --- |
| Schedule, claim and finish jobs | [Scheduler](../../packages/ml_delivery/src/ml_delivery/scheduling.py) and [control journal](../../packages/ml_adapters/src/ml_adapters/control.py) | One worker owns a generation. A stale worker cannot publish. |
| Release a model | [Registry](../../packages/ml_adapters/src/ml_adapters/registry.py) | Commit the decision, reserved observations and active version together. A retry must return the original receipt. |
| Seal an assessment | [Assessment](../../packages/ml_delivery/src/ml_delivery/assessment.py) | Claim each observation once. Verify the same report after restoring the workspace. |
| Scan historical data and predictions | [DuckDB adapter](../../packages/ml_adapters/src/ml_adapters/duckdb_store.py) | Preserve data types, row counts, time order and historical results within the memory budget. |
| Store model files | [Artifact store](../../packages/ml_adapters/src/ml_adapters/artifacts.py) | Verify bytes before use. Never point a release at an incomplete object. |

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

## M19d decision criteria

The scheduler also holds host file locks. Changing the database alone cannot coordinate
workers on different hosts. Compare complete operations before choosing a driver or schema.

1. Agree on expected concurrent workers, peak jobs per minute, maximum p95 claim latency,
   recovery time, operating cost and installation constraints with a named consumer.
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
