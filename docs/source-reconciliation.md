# Reconcile a local table with its owner’s records

Use this Python workflow for a CSV file or a trusted local DuckDB table that fits
in memory. You need the producer’s version, preparation revision and units.
Obtain the expected values, row count and control totals independently from the
data owner. Reconciliation checks those statements against each other and the
table. It cannot verify how a value was measured.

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
        units={"order_id": "id", "amount": "usd-cent"},
    ),
    expected_rows=2,
    controls=(ControlTotal(column="amount", expected="250"),),
)
producer = SourceDeclaration(
    source_version="close-1",
    preparation_revision="import-1",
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
  Continue to use [delivery intake](import-and-export.md) for feature timing, label
  maturity, split validation and freezing.

For the cross-format checks run `uv run --locked python -m pytest -q tests/test_reconciliation.py`.
The [fixture](../tests/test_reconciliation.py) compares an independently loaded SQL
table with a CSV file using batches of one, two and ten rows.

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
