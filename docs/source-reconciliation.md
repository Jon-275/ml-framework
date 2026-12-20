# Reconcile a local table with its owner’s records

Use this Python workflow for a CSV file or a trusted local DuckDB table.
Choose [batch freezing](#freeze-a-table-in-batches) for larger sources.
You need the producer’s version, preparation revision and units.
Obtain the expected values, row count and control totals independently from the
data owner. Reconciliation checks those statements against each other and the
table. It cannot verify how a value was measured.

## Import existing Parquet files

In the 1.1.1 candidate, direct and batched reads require exactly the declared
physical columns. A pandas index saved as a separate field could previously
disappear during a direct read. Export with `frame.to_parquet(path, index=False)`
when the index is incidental. If it carries identity, make it a named key column
first and declare that column. Reconcile keys and exact totals with the original
source before replacing an older snapshot. A rounded key cannot be recovered
from stored predictions.

## Try a two-row ledger

From the framework root run `uv sync --locked`. Save this example as
`work/ledger.py` after creating the `work` directory. It creates and removes
a temporary CSV file.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from ml_adapters import FileSource
from ml_contracts import ColumnSpec, DatasetSpec, SplitSpec
from ml_contracts.intake import ControlTotal
from ml_framework.reconciliation import Expectations, SourceDeclaration, reconcile

dataset = DatasetSpec(
    dataset_id="orders",
    columns=(
        ColumnSpec(name="order_id", dtype="string"),
        ColumnSpec(name="amount", dtype="integer"),
    ),
    primary_key=("order_id",),
    features=("amount",),
    split=SplitSpec(strategy="random"),
)
owner = Expectations(
    dataset=dataset,
    declaration=SourceDeclaration(
        source_version="close-1",
        preparation_revision="import-1",
        close_revision="ledger-7",
        units={"order_id": "id", "amount": "usd-cent"},
    ),
    expected_rows=2,
    controls=(ControlTotal(column="amount", expected="250"),),
)
producer = SourceDeclaration(
    source_version="close-1",
    preparation_revision="import-1",
    close_revision="ledger-7",
    units={"order_id": "id", "amount": "usd-cent"},
)
with TemporaryDirectory() as folder:
    path = Path(folder) / "orders.csv"
    path.write_text("order_id,amount\n002,200\n001,50\n", encoding="utf-8")
    result = reconcile(FileSource(path), producer, owner, batch_size=1)

print(result.rows, result.read(dataset)["order_id"].tolist())
```

Run `uv run --locked python work/ledger.py`. Expect `2 ['001', '002']`. The result
retains the checked rows in primary key order after the source closes. Change 200 to
201 and run again. Expect a control total mismatch. Reconcile the source with the
owner and repeat the entire read before using any rows.

For an existing DuckDB database, import `DuckDBSource` from `ml_adapters` and replace
`FileSource(path)` with `DuckDBSource(database_path, "orders")`. Use the same reviewed
contract for equivalent columns. The read uses a single read-only query and disables
external access and Python replacement scans. Follow the [workspace policy](roadmap/trust.md).

## What to retain

Keep the declarations, approved expectations, `result.expectations_digest` and
`result.logical_digest` with the source record. Matching totals can hide a replaced
key or compensating changes. For a repeat read, set `owner.logical_digest` when
constructing the expectations to require the previously approved table. Never
derive that expectation from the file being checked.

- Declare every column and unit, including identifiers. Use UTC for timestamp units.
  Supply zoned ISO timestamps with at most six fractional digits or DuckDB
  timestamps with time zone. The reader normalizes instants to UTC.
- Supply at least one numeric total in decimal text. Use integers for minor units.
  Use decimal text in CSV or DECIMAL in DuckDB for a controlled float column.
  Controls use exact source decimals. The reader refuses missing controls,
  binary float storage for controlled values and decimal changes on conversion
  through the framework’s float representation.
- Treat every individual batch as provisional. The [adapters](../packages/ml_adapters/src/ml_adapters/snapshots.py)
  read in chunks. The [reconciler](../packages/ml_framework/src/ml_framework/reconciliation.py)
  holds the full table to check global keys and counts. It publishes no snapshot.
  Use the batch workflow below to save a reconciled source snapshot.

For the cross-format checks run `uv run --locked python -m pytest -q tests/test_reconciliation.py`.
The [fixture](../tests/test_reconciliation.py) compares an independently loaded SQL
table with a CSV file using batches of one, two and ten rows.

## Freeze a table in batches

Use `ml_delivery.intake.freeze_batches` when the table may exceed available
memory. Use a private workspace on a local disk. The call holds the workspace
lock through the read and writes a snapshot under `snapshots/<id>`. It creates
a temporary SQLite index in the same store. Allow space for the rows, index
and final Parquet file together. No database service is required.

Append this block to the ledger example and rerun it. The example creates
another temporary workspace and removes it on exit. For a large source, use
only this workflow and the declarations above. Skip the in-memory read.

```python
from datetime import UTC, datetime

from ml_delivery.intake import freeze_batches

with TemporaryDirectory() as folder:
    workspace = Path(folder)
    path = workspace / "orders.csv"
    path.write_text("order_id,amount\n002,200\n001,50\n", encoding="utf-8")
    cutoff = datetime(2026, 1, 31, tzinfo=UTC)
    saved = freeze_batches(
        workspace,
        FileSource(path),
        producer,
        owner,
        "orders-1",
        as_of=cutoff,
        batch_size=1,
    )
    retry = freeze_batches(
        workspace,
        FileSource(path),
        producer,
        owner,
        "orders-1",
        as_of=cutoff,
        batch_size=2,
    )
    print(saved.reference.row_count, saved == retry)
```

Expect `2 True`. Use the actual observation cutoff for your source. When
`time_column` is set, the reader rejects observations after that instant.
The preparation revision is `batch-v1:` followed by the digest of the approved
expectations. Retain those expectations separately. This workflow checks
source data only. For decision mappings, feature availability, label maturity,
split checks and export, use [mapped CSV intake](import-and-export.md).

The default batch size is 4,096 rows. It limits source frames, sorted output
groups and readback batches. Memory also depends on row width, the database
cache and Parquet metadata, which grows with the number of groups. The
existing `SnapshotStore.load` reader and training workflows can still hold
the whole table in memory.

### Trace a snapshot to its source

For a reconciled snapshot, supply the same `close_revision` in the producer
and owner declarations. This identifies the agreed revision of the closed
records. The example uses `ledger-7`. Use a new snapshot ID if any input
or declaration changes. Keep credentials, names and source paths out of
revision labels. Store the manifest privately with the data.

Add this check inside the second temporary workspace after the retry.

```python
    from ml_adapters import SnapshotStore

    manifest, rows = SnapshotStore(workspace / "snapshots").load("orders-1")
    assert manifest == saved and manifest.expectations == owner
    assert manifest.unknown_fields == ()
    print(manifest.schema_version, producer.close_revision, rows["amount"].sum())
```

Expect `0.2.0 ledger-7 250`. The last number is the sum in US cents.

| Question | Where to look |
| --- | --- |
| Which source and transformation? | `expectations.declaration.source_version` and `preparation_revision`. For [historical inputs](history.md#check-a-replay), use `"history-" + first.digest` to bind the recipe, full input and selected rows. |
| Which close and units? | `expectations.declaration.close_revision` and `units`. The observation cutoff is `reference.as_of`. |
| Which totals passed? | `expectations.expected_rows` and `controls` are the checked targets. Keep the independent owner record. |
| What was available and how should rows split? | `spec.columns` and `spec.split` are declarations. Training records the actual split later. The two-row example only tests intake. |
| What can I verify? | Compare `manifest.digest()` to a separately retained digest. The store checks the file hash, row count and logical digest. |

Use `ml-contracts validate snapshot-manifest PATH` to check the document
alone. This cannot authenticate a source, prove approval or check the
Parquet file. Match the result to trusted evidence before reusing data.
Use timestamps with whole-minute offsets, at most six fractional digits
and a representable UTC instant. A changed dataset digest stops the read
even when two numeric settings compare equal in Python.

Direct freezes and batches without a close revision keep format `0.1.0`.
An absent version also means `0.1.0`. The reader returns `expectations=None`
and lists the unavailable controls, units, close and separate producer
preparation revision in `unknown_fields`. Keep the original reference.
Do not guess the close from the cutoff or interpret a digest as a recipe.
For rollback, reopen the old snapshot in its original environment.
Older readers may reject format `0.2.0`. Never remove fields to make it fit.

Run `devloop tasks verify --task snapshot-manifests` from a synced checkout.
The [local checks](../tests/test_snapshot_manifest.py) at `21dabdb` reloaded
the same two keys and 250 cents after reversed DuckDB reads at batch sizes
two and one. Changing 200 to 201 failed the total check. Reducing 50 to
49 at the same time passed the total but failed the pinned logical digest.
Retries after simulated flush and rename errors preserved one complete pair.

### Recover a failed read

- Check the closed source revision, keys, units, counts, totals, cutoff and
  free disk space. Repeat the entire read. A valid prefix is never published.
- If publication is uncertain, retry with the same ID and unchanged inputs.
  The reader verifies saved bytes and compares every row before returning
  the original manifest. A new batch size or input order is fine.
- Avoid Arrow’s virtual field names `__filename`, `__fragment_index`,
  `__batch_index` and `__last_in_fragment`. The existing reader cannot
  distinguish them from stored fields. Rename them in the source and
  update the approved schema before retrying.
- Preserve incomplete or damaged destinations for investigation. Choose a
  new ID when correcting data or changing controls, revision or cutoff.
- A process termination can leave private `.snapshot-*` directories. They
  can contain source values. After confirming all writers have stopped,
  follow the [workspace policy](roadmap/trust.md) for retention and removal.
  Do not resume from these directories. The local rename protects readers
  during publication. Power-loss durability depends on the filesystem.

On December 19, 2026 UTC, the local automated check at `11edb36` used the
[staging tests](../tests/test_staging.py) and [source fixture](../tests/test_reconciliation.py).
Run `devloop tasks verify --task batch-snapshots` to repeat the suite.
CSV and DuckDB returned one identical three-row manifest across a retry
at each of three batch sizes. Duplicate keys across batches, malformed final
records and interrupted reads left no new visible snapshot. In a separate
process check, exit immediately before the rename left no visible ID.
Exit just after it left one complete pair. Two retries preserved both digests.
The 0.1.1 reader recovered the nullable integer 9,007,199,254,740,993 exactly
from that fixture. Check your own historical inputs before upgrading.

Review found that four virtual field names passed the first check and then
failed in the existing reader. At `7699a77`, all four failed before publication.
The batch test also verifies output groups of two rows and one row, then
reads the saved data in three one-row batches on retry.

### Verify recovery after a writer stops

Run `devloop tasks verify --task snapshot-recovery` in a synced checkout.
The [recovery drill](../tests/test_snapshot_recovery.py) at `29249ff`
uses three disposable workspaces. A [child writer](../tests/fixtures/snapshot_writer.py)
exits without cleanup. Each retry reads all 20 synthetic orders again.

On December 19, 2026 UTC, local automated checks matched every expected
count below. The Devloop core and security reviewers checked the drill.
The first exit followed a readback of keys `001`, `002` and `003` with
amounts 1, 2 and 3 in the open transaction, before commit.

| Interruption | Visible snapshots before retry | After each of two retries |
| --- | ---: | ---: |
| First three rows staged | 0 | 1 |
| Immediately before directory rename | 0 | 1 |
| Immediately after rename, before acknowledgement | 1 | 1 |

The first retry reversed the input in batches of seven. The next read
used the original order in batches of four. Every published copy retained
keys `001` through `020` in order with amounts 1 through 20 US cents.
The check compared the logical digest to an independent encoding of those
rows and verified the file hash. The manifest and Parquet bytes matched
the first published pair in each workspace. Hidden stages remained private.

Swapping the first two amounts preserved the 210-cent total. Without a
pinned input digest, the writer still refused the change under the same
ID. If this happens, preserve the workspace and reconcile the source
with its owner. Use a new ID for corrected data.

Freezing creates no training receipt. After the lost acknowledgement,
the drill ran `ml-delivery tabular-run` on the surviving snapshot. It
repeated the command after both retries and the rejected edit.
The CLI result matched the journal, including the snapshot reference
and manifest digest. `ml-delivery status` reported one successful attempt.
The release registry showed no active model after either run.
M08b passed locally with no remaining exceptions.
These local process exits do not establish
power-loss durability or independent operator replay.

## Qualify a consumer adapter

Use [the expense example](../examples/expense_source.py) to connect a new
application. It runs outside the installed framework. The application supplies
an immutable tuple of records from a closed ledger. Each record contains a cost
center, zoned close timestamp, actual expense in integer US cents, invoice ID
and memo, in that order. Use text for populated fields and `None` for missing
values. This example holds its source in memory.

Implement `batches(spec, *, batch_size)` in the consumer. Yield nonempty frames
of at most that many rows and close any open resources when the generator ends.
Preserve raw cells until reconciliation. Reject an invalid layout before a
table library can fill missing fields. Keep credentials and extraction policy
in the consumer. Give the adapter to `reconcile` or `freeze_batches` in place
of `FileSource(path)`.

Run the [shared tests](../tests/test_consumer_source.py) from the synced
repository. They use synthetic expenses and temporary snapshots.

```sh
uv run --locked python -m pytest -q tests/test_consumer_source.py
```

On December 19, 2026 UTC, the local automated check at `b23adec` passed for
both CSV and the expense adapter. Four records totaled 50,000 cents. At batch
sizes 1, 2 and 10, both readers returned the same UTC instants, ordered keys,
values and missing cells. A reversed read through the other adapter returned
the original manifest. Rejected inputs exposed no test marker in the checked
errors and left the prior snapshot intact. Compensating edits passed the total
check and failed the pinned digest check.

For a failure, discard provisional batches and verify the closed extract and
approved controls before repeating the whole read. This check covers the
synthetic adapter. A live ledger still needs access approval and independent
[finance review](roadmap/pilots.md).

## Input and compatibility limits

Read a closed revision from an operator-controlled directory. Keep the file immutable
until the read finishes. The CSV reader compares size and nanosecond modification and
change timestamps on its open file before and after reading. This detects ordinary
in-place writes. It cannot authenticate a source or detect every possible edit.

The shared normalizer now preserves large nullable integers when a column includes
missing values. Earlier reads could round integers above 2⁵³ through a floating-point
intermediate. Review affected source records and existing snapshots against exact
producer values. A corrected input can fail a prior digest check. Preserve the old
snapshot and its environment. Create a new revision after reconciliation.

Keep numeric cells to at most 512 characters, with at most three exponent digits.
Use canonical integer text for integer columns. Expected decimal totals accept up to
1,024 characters without an exponent. These are validation limits for this API.
