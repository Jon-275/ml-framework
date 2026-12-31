"""File/SQL extraction and create-only, digest-verified Parquet snapshots."""

from __future__ import annotations

import hashlib
import os
import re
import stat
import tempfile
from collections.abc import Callable, Generator, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from itertools import batched
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from ml_contracts import DatasetSpec, DataSnapshotRef, Expectations, load_contract
from ml_contracts import SnapshotManifest as SnapshotManifest
from ml_contracts.cli_convention import make_envelope
from ml_contracts.csv_format import iter_csv, parse_csv
from ml_contracts.errors import ErrorEnvelope
from ml_framework.data import DataSource, normalize, table_digest

from .duckdb_store import connect_duckdb

#: How many saved ids a not-found message lists.
_LISTED = 10
_SNAPSHOT_ID = re.compile(r"[a-z][a-z0-9_.-]{0,127}")


class SnapshotNotFoundError(FileNotFoundError):
    """No snapshot with the requested id is saved in the store.

    A ``FileNotFoundError``, as before, that names the snapshots that do exist
    and carries its own ``SNAPSHOT_NOT_FOUND`` envelope (field ``snapshot``).
    """

    def __init__(self, snapshot_id: str, root: Path, known: tuple[str, ...]) -> None:
        """Create the error for ``snapshot_id`` in ``root``, which holds ``known``."""
        hint = (
            "saved snapshots: "
            + ", ".join(known[:_LISTED])
            + (", ..." if len(known) > _LISTED else "")
            if known
            else "no snapshots are saved there yet"
        )
        self.snapshot_id = snapshot_id
        self.message = f"no snapshot {snapshot_id!r} in {root}; {hint}"
        super().__init__(self.message)

    def __str__(self) -> str:
        """The message (not ``FileNotFoundError``'s errno form)."""
        return self.message

    @property
    def envelope(self) -> ErrorEnvelope:
        """The error as a ``SNAPSHOT_NOT_FOUND`` envelope naming the ``snapshot`` option."""
        return make_envelope("SNAPSHOT_NOT_FOUND", self.message, "snapshot")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def identifier(name: str) -> str:
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}", name) is None:
        raise ValueError("invalid SQL identifier")
    return '"' + name + '"'


def _check_columns(schema: pa.Schema, spec: DatasetSpec) -> None:
    """Check physical names even if the reader yields no rows."""
    if sorted(schema.names) != sorted(c.name for c in spec.columns):
        raise ValueError("unexpected columns")


def _arrow_frame(batch: pa.RecordBatch, spec: DatasetSpec) -> pd.DataFrame:
    """Keep nullable integers and decimals out of pandas float inference."""
    columns: dict[str, list[object]] = {}
    for column in spec.columns:
        values = batch.column(column.name).to_pylist()
        if column.dtype == "integer":
            # A scaled decimal such as 42.00 is an integer. Leave fractional
            # values intact for normalize to reject, even outside float precision.
            values = [int(v) if isinstance(v, Decimal) and v == int(v) else v for v in values]
        columns[column.name] = values
    return pd.DataFrame(columns, dtype=object)


def _read_batches(batches: Generator[pd.DataFrame, None, None], spec: DatasetSpec) -> pd.DataFrame:
    """Validate the entire direct read, including keys spanning batch boundaries."""
    frames = list(batches)
    if not frames:
        raise ValueError("empty dataset")
    return normalize(pd.concat(frames, ignore_index=True), spec)


@dataclass(frozen=True)
class ApprovedBatchSource:
    """Adapt a service-provided batch stream to DataSource with independently approved pins.

    The service binds the read callback to one source revision and grants the entire
    unordered set of batch IDs. Only the complete normalized table is exposed.
    """

    reader: Callable[[], Iterable[tuple[str, pd.DataFrame]]]
    batch_ids: tuple[str, ...]
    spec_digest: str
    logical_digest: str
    authorize: Callable[[], bool]

    def read(self, spec: DatasetSpec) -> pd.DataFrame:
        """Reconcile every batch and cross-batch key before handing data to the freezer."""
        if self.authorize() is not True or spec.digest() != self.spec_digest:
            raise PermissionError("batch source unavailable")
        pending = set(self.batch_ids)
        if (
            not pending
            or len(pending) != len(self.batch_ids)
            or any(not isinstance(name, str) or not name.strip() for name in pending)
        ):
            raise ValueError("invalid approved batch identity")
        frames = []
        for name, batch in self.reader():
            if self.authorize() is not True:
                raise PermissionError("batch source expired")
            if name not in pending:
                raise ValueError("unexpected or duplicate batch")
            pending.remove(name)
            frames.append(normalize(batch, spec))
        if pending:
            raise ValueError("missing batch")
        result = normalize(pd.concat(frames, ignore_index=True), spec)
        if table_digest(result, spec) != self.logical_digest:
            raise ValueError("batch source changed")
        if self.authorize() is not True:
            raise PermissionError("batch source expired")
        return result


@dataclass(frozen=True)
class FileSource:
    """A CSV or Parquet file holding one dataset.

    A CSV is read with :func:`ml_contracts.csv_format.parse_csv` in the
    declared ``encoding`` (UTF-8 by default): a record with the wrong number
    of fields, a repeated or blank column name, or bytes invalid in the
    encoding fail the whole file with the row and a stable code, instead of
    being shifted or padded. Values are text, and an empty cell is missing,
    until :func:`ml_framework.data.normalize` types them by the spec.
    """

    path: Path
    encoding: str = "utf-8"

    def batches(self, spec: DatasetSpec, *, batch_size: int) -> Generator[pd.DataFrame, None, None]:
        """Stream provisional CSV or Parquet records. Discard all batches on any failure."""
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("expected a positive batch size")
        if self.path.suffix not in (".csv", ".parquet"):
            raise ValueError("source must be CSV or Parquet")
        names = [c.name for c in spec.columns]
        try:
            with self.path.open("rb") as stream:
                before = os.fstat(stream.fileno())
                if self.path.suffix == ".parquet":
                    with pq.ParquetFile(stream) as reader:
                        _check_columns(reader.schema_arrow, spec)
                        for record in reader.iter_batches(batch_size=batch_size):
                            yield _arrow_frame(record, spec)
                else:
                    rows = iter_csv(stream, encoding=self.encoding, columns=names)
                    for batch in batched(rows, batch_size):
                        cells = [[row[k] or None for k in names] for row in batch]
                        yield pd.DataFrame(cells, columns=names, dtype=object)
                after = os.fstat(stream.fileno())
                if (
                    before.st_size != after.st_size
                    or before.st_mtime_ns != after.st_mtime_ns
                    or before.st_ctime_ns != after.st_ctime_ns
                ):
                    raise ValueError("source changed during read")
            return
        except (pa.ArrowException, OSError, LookupError, ValueError, OverflowError):
            pass
        if self.path.suffix == ".parquet":
            raise ValueError("Parquet batch read failed")
        raise ValueError("CSV batch read failed")

    def read(self, spec: DatasetSpec) -> pd.DataFrame:
        """The file's rows, checked and typed by ``spec``.

        Raises:
            ValueError: the file is not CSV or Parquet, fails a CSV check
                (:class:`~ml_contracts.csv_format.CSVValidationError`) or does
                not match ``spec``.
        """
        if self.path.suffix == ".csv":
            table = parse_csv(
                self.path.read_bytes(), encoding=self.encoding, source=f"CSV {self.path}"
            )
            frame = pd.DataFrame(
                [[None if value == "" else value for value in row] for row in table.rows],
                columns=list(table.header),
                dtype=object,
            )
        elif self.path.suffix == ".parquet":
            return _read_batches(self.batches(spec, batch_size=65536), spec)
        else:
            raise ValueError("source must be CSV or Parquet")
        return normalize(frame, spec)


@dataclass(frozen=True)
class DuckDBSource:
    database: Path
    table: str

    def batches(self, spec: DatasetSpec, *, batch_size: int) -> Generator[pd.DataFrame, None, None]:
        """Read provisional Arrow batches without rounding decimals through floats."""
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("expected a positive batch size")
        table = identifier(self.table)
        settings = {"enable_external_access": False, "python_enable_replacements": False}
        try:
            with connect_duckdb(self.database, read_only=True, config=settings) as connection:
                cursor = connection.execute("SELECT * FROM query_table(?)", [table])
                # DuckDB 1.4 exposes the Arrow reader under its earlier name.
                read = getattr(cursor, "to_arrow_reader", None) or cursor.fetch_record_batch
                with read(batch_size) as reader:
                    _check_columns(reader.schema, spec)
                    for batch in reader:
                        yield _arrow_frame(batch, spec)
            return
        except (duckdb.Error, pa.ArrowException, OSError, ValueError, OverflowError, LookupError):
            pass
        raise ValueError("DuckDB batch read failed")

    def read(self, spec: DatasetSpec) -> pd.DataFrame:
        """Read the restricted table and validate keys across all Arrow batches."""
        return _read_batches(self.batches(spec, batch_size=65536), spec)


def replace_source(database: Path, table: str, frame: pd.DataFrame, spec: DatasetSpec) -> None:
    table_sql = identifier(table)
    frame = normalize(frame, spec)
    database.parent.mkdir(parents=True, exist_ok=True)
    with connect_duckdb(database) as connection:
        connection.register("_source_frame", frame)
        connection.execute(f"CREATE OR REPLACE TABLE {table_sql} AS SELECT * FROM _source_frame")  # nosec B608 - validated by identifier()


class SnapshotReader:
    """Read verified snapshots without creating a workspace or its storage directory."""

    def __init__(self, root: Path):
        self.root = root.resolve()

    def _directory(self, snapshot_id: str) -> Path:
        if _SNAPSHOT_ID.fullmatch(snapshot_id) is None:
            raise ValueError("invalid snapshot ID")
        return self.root / snapshot_id

    def snapshot_ids(self) -> tuple[str, ...]:
        """The ids of the snapshots saved in this store, sorted."""
        try:
            directories = list(self.root.iterdir())
        except FileNotFoundError:
            return ()
        names = []
        for directory in directories:
            if _SNAPSHOT_ID.fullmatch(directory.name):
                try:
                    mode = (directory / "manifest.json").stat().st_mode
                except (FileNotFoundError, NotADirectoryError):
                    continue
                if stat.S_ISREG(mode):
                    names.append(directory.name)
        return tuple(sorted(names))

    def load(self, snapshot_id: str) -> tuple[SnapshotManifest, pd.DataFrame]:
        """The manifest and verified rows of snapshot ``snapshot_id``.

        Raises:
            SnapshotNotFoundError: no snapshot ``snapshot_id`` is saved here.
            ValueError: the id is invalid, or the saved bytes or rows do not
                match the manifest.
        """
        manifest = self._manifest(snapshot_id)
        reference = manifest.reference
        path = self._directory(snapshot_id) / reference.artifact_ref
        frame = FileSource(path).read(manifest.spec)
        if (
            len(frame) != reference.row_count
            or table_digest(frame, manifest.spec) != manifest.logical_digest
        ):
            raise ValueError("snapshot logical rows do not match manifest")
        return manifest, frame

    def _manifest(self, snapshot_id: str) -> SnapshotManifest:
        """Verify identity, schema and file bytes before either form of row verification."""
        directory = self._directory(snapshot_id)
        try:
            raw = (directory / "manifest.json").read_bytes()
        except FileNotFoundError:
            raise SnapshotNotFoundError(snapshot_id, self.root, self.snapshot_ids()) from None
        manifest = load_contract("snapshot-manifest", raw)
        if not isinstance(manifest, SnapshotManifest):
            raise ValueError("unexpected manifest type")
        reference = manifest.reference
        if reference.snapshot_id != snapshot_id:
            raise ValueError("snapshot manifest identity mismatch")
        path = directory / "data.parquet"
        if sha256_file(path) != reference.content_sha256:
            raise ValueError("snapshot bytes do not match manifest")
        return manifest


class SnapshotStore(SnapshotReader):
    """Freeze and read immutable input snapshots under a local directory."""

    def __init__(self, root: Path):
        super().__init__(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def freeze(
        self,
        source: DataSource,
        spec: DatasetSpec,
        snapshot_id: str,
        *,
        source_version: str,
        preparation_revision: str,
        as_of: datetime,
    ) -> SnapshotManifest:
        destination = self._directory(snapshot_id)
        if as_of.tzinfo is None or as_of.utcoffset() is None:
            raise ValueError("snapshot as_of must be timezone-aware")
        frame = normalize(source.read(spec), spec)
        if spec.time_column is not None and frame[spec.time_column].max() > as_of:
            raise ValueError("snapshot contains observations after as_of")
        logical = table_digest(frame, spec)
        if destination.exists():
            previous, _ = self.load(snapshot_id)
            if (
                previous.expectations,
                previous.logical_digest,
                previous.spec.digest(),
                previous.reference.source_version,
                previous.reference.preparation_revision,
                previous.reference.as_of,
            ) != (None, logical, spec.digest(), source_version, preparation_revision, as_of):
                raise ValueError("snapshot ID already binds different data or lineage")
            return previous
        with tempfile.TemporaryDirectory(prefix=".snapshot-", dir=self.root) as scratch:
            stage = Path(scratch) / "ready"
            stage.mkdir(mode=0o700)
            frame.to_parquet(stage / "data.parquet", engine="pyarrow", index=False)
            return self._publish(
                stage,
                spec,
                snapshot_id,
                logical,
                len(frame),
                source_version,
                preparation_revision,
                as_of,
            )

    def _publish(
        self,
        stage: Path,
        spec: DatasetSpec,
        snapshot_id: str,
        logical: str,
        count: int,
        source_version: str,
        preparation_revision: str,
        as_of: datetime,
        expectations: Expectations | None = None,
    ) -> SnapshotManifest:
        """Publish only the finished pair. Even older catalogs cannot see nested stages."""
        destination = self._directory(snapshot_id)
        parquet = stage / "data.parquet"
        reference = DataSnapshotRef(
            snapshot_id=snapshot_id,
            dataset_digest=spec.digest(),
            content_sha256=sha256_file(parquet),
            artifact_ref="data.parquet",
            source_version=source_version,
            preparation_revision=preparation_revision,
            as_of=as_of,
            extracted_at=datetime.now(UTC),
            row_count=count,
        )
        if expectations is None:
            manifest = SnapshotManifest(spec=spec, reference=reference, logical_digest=logical)
        else:
            manifest = SnapshotManifest(
                schema_version="0.2.0",
                spec=spec,
                reference=reference,
                logical_digest=logical,
                expectations=expectations,
            )
        (stage / "manifest.json").write_text(manifest.model_dump_json(indent=2) + "\n")
        # Flush both files before publishing the directory in the same filesystem.
        for path in (parquet, stage / "manifest.json"):
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
        os.rename(stage, destination)
        return manifest
