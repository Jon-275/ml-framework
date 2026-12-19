# Choose storage by workload

**Decision for the local candidate.** Keep the current files readable. Start a PostgreSQL
trial for shared scheduling and release decisions before committing to a storage interface.
Keep the evaluation engine independent of database drivers. The local trial below measures
write conflicts. It does not establish a production capacity or authorize a migration.

| Workload | Current implementation | Requirement for a replacement |
| --- | --- | --- |
| Schedule, claim and finish jobs | [Scheduler](../../packages/ml_delivery/src/ml_delivery/scheduling.py) and [control journal](../../packages/ml_adapters/src/ml_adapters/control.py) | One worker owns a generation. A stale worker cannot publish. |
| Release a model | [Registry](../../packages/ml_adapters/src/ml_adapters/registry.py) | Commit the decision, reserved observations and active version together. A retry must return the original receipt. |
| Seal an assessment | [Assessment](../../packages/ml_delivery/src/ml_delivery/assessment.py) | Claim each observation once. Verify the same report after restoring the workspace. |
| Scan historical data and predictions | [DuckDB adapter](../../packages/ml_adapters/src/ml_adapters/duckdb_store.py) | Preserve data types, row counts, time order and historical results within the memory budget. |
| Store model files | [Artifact store](../../packages/ml_adapters/src/ml_adapters/artifacts.py) | Verify bytes before use. Never point a release at an incomplete object. |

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
