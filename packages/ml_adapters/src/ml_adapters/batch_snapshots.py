"""Local, disk-backed reconciliation for immutable snapshot publication."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, suppress
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from ml_contracts import DatasetSpec
from ml_contracts.sqlite import connect_sqlite
from ml_framework.data import normalize, ordered_digest, row_key, scalar
from ml_framework.reconciliation import (
    BatchSource,
    Expectations,
    SourceDeclaration,
    consume_batches,
)
from ml_framework.timestamps import EvidenceTime
from pydantic import TypeAdapter

from .snapshots import SnapshotManifest, SnapshotStore


class _Rows:
    """Keep one disk row per full typed key. Each scan uses the primary index."""

    def __init__(self, db: sqlite3.Connection, spec: DatasetSpec, cutoff: datetime):
        """Generate positional SQL names only. Values retain their SQLite storage classes."""
        self.db, self.spec, self.cutoff = db, spec, cutoff
        self.names = [c.name for c in spec.columns]
        self.positions = [self.names.index(name) for name in spec.primary_key]
        keys = ",".join(f"k{i}" for i in range(len(self.positions)))
        db.execute("PRAGMA cache_size=-4096")
        db.execute(f"CREATE TABLE rows_({keys},cells,PRIMARY KEY({keys})) WITHOUT ROWID")
        marks = ",".join("?" for _ in range(len(self.positions) + 1))
        self.insert = f"INSERT INTO rows_ VALUES({marks})"
        self.scan = f"SELECT cells FROM rows_ ORDER BY {keys}"

    def add(self, frame: pd.DataFrame) -> None:
        """Reject future observations and duplicate keys, including across reads."""
        time = self.spec.time_column
        if time is not None and frame[time].max() > self.cutoff:
            raise ValueError("observation after cutoff")
        for row in frame.itertuples(index=False, name=None):
            key = tuple(scalar(row[i]) for i in self.positions)
            self.db.execute(self.insert, (*key, row_key(row)))

    def strings(self) -> Iterator[str]:
        """Read canonical payloads in typed key order without collecting a full table."""
        for (cells,) in self.db.execute(self.scan):
            yield cells

    def write(self, path: Path, size: int) -> None:
        """Use explicit types even when the first group has only nulls in a column."""
        types = {
            "integer": pa.int64(),
            "float": pa.float64(),
            "boolean": pa.bool_(),
            "datetime": pa.timestamp("us", tz="UTC"),
            "string": pa.string(),
        }
        schema = pa.schema([(c.name, types[c.dtype]) for c in self.spec.columns])

        def tables() -> Iterator[pa.Table]:
            """Include pandas metadata so older readers retain nullable integer precision."""
            for group in batched(self.strings(), size):
                frame = pd.DataFrame(
                    [json.loads(line) for line in group], columns=self.names, dtype=object
                )
                yield pa.Table.from_pandas(
                    normalize(frame, self.spec), schema=schema, preserve_index=False
                )

        chunks = tables()
        first = next(chunks)
        with pq.ParquetWriter(path, first.schema) as writer:
            writer.write_table(first)
            for table in chunks:
                writer.write_table(table)

    def verify(self, path: Path, size: int) -> None:
        """Compare every saved value and its position with the reconciled index."""
        # The existing pandas reader resolves dataset fields, including Arrow's
        # virtual columns. Validate that projection without prefetching the file.
        ds.dataset(path, format="parquet").scanner(batch_size=size)
        with pq.ParquetFile(path) as reader:
            if reader.schema_arrow.names != self.names:
                raise ValueError("wrong snapshot columns")
            persisted = (
                row_key(row)
                for batch in reader.iter_batches(batch_size=size)
                for row in batch.to_pandas().itertuples(index=False, name=None)
            )
            for saved, expected in zip(persisted, self.strings(), strict=True):
                if saved != expected:
                    raise ValueError("stored row mismatch")


def stage_snapshot(
    store: SnapshotStore,
    source: BatchSource,
    declared: SourceDeclaration,
    expected: Expectations,
    snapshot_id: str,
    *,
    as_of: datetime,
    batch_size: int,
) -> SnapshotManifest:
    """Freeze under the caller's workspace lock. Never reuse provisional rows."""
    destination = store._directory(snapshot_id)
    message = "source read or validation failed"
    # Drivers and filesystem errors can contain private values. Leave the handler
    # before raising the public failure, including after a lost acknowledgement.
    with suppress(Exception):
        cutoff = TypeAdapter(EvidenceTime).validate_python(as_of).astimezone(UTC)
        spec = expected.dataset
        revision = expected.batch_revision
        evidence = expected if declared.close_revision is not None else None
        with (
            TemporaryDirectory(dir=store.root, prefix=".snapshot-") as folder,
            closing(connect_sqlite(Path(folder) / "index.db", wal=False)) as db,
        ):
            rows = _Rows(db, spec, cutoff)
            consume_batches(source, declared, expected, batch_size, rows.add)
            db.commit()
            digest = ordered_digest(rows.strings(), spec)
            if expected.logical_digest is not None and digest != expected.logical_digest:
                raise ValueError("logical digest mismatch")
            message = "snapshot publication could not be confirmed"
            try:
                destination.lstat()
            except FileNotFoundError:
                pass
            else:
                prior = store._manifest(snapshot_id)
                ref = prior.reference
                if (
                    prior.expectations,
                    prior.logical_digest,
                    ref.dataset_digest,
                    ref.row_count,
                    ref.source_version,
                    ref.preparation_revision,
                    ref.as_of,
                ) != (
                    evidence,
                    digest,
                    spec.digest(),
                    expected.expected_rows,
                    declared.source_version,
                    revision,
                    cutoff,
                ):
                    message = "snapshot ID already binds different data or lineage"
                    raise ValueError(message)
                rows.verify(destination / ref.artifact_ref, batch_size)
                return prior
            stage = Path(folder) / "ready"
            stage.mkdir(mode=0o700)
            path = stage / "data.parquet"
            rows.write(path, batch_size)
            rows.verify(path, batch_size)
            return store._publish(
                stage,
                spec,
                snapshot_id,
                digest,
                expected.expected_rows,
                declared.source_version,
                revision,
                cutoff,
                evidence,
            )
    raise ValueError(message)
