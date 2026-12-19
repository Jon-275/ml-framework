"""Visibility, full-key ordering and immutable retry across publication faults."""

import os
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from traceback import format_exception
from unittest.mock import patch

import pandas as pd
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from ml_adapters import FileSource
from ml_adapters.control import LockBusyError
from ml_adapters.snapshots import SnapshotManifest, SnapshotStore
from ml_contracts import ColumnSpec, DatasetSpec, SplitSpec
from ml_contracts.intake import ControlTotal
from ml_delivery import intake
from ml_framework.data import table_digest
from ml_framework.reconciliation import BatchSource, Expectations, SourceDeclaration

CUTOFF = datetime(2026, 2, 1, tzinfo=UTC)
SPEC = DatasetSpec(
    dataset_id="orders",
    columns=(
        ColumnSpec(name="account", dtype="integer"),
        ColumnSpec(name="period", dtype="datetime"),
        ColumnSpec(name="units", dtype="integer"),
        ColumnSpec(name="memo", dtype="string", nullable=True),
        ColumnSpec(name="optional", dtype="integer", nullable=True),
    ),
    primary_key=("account", "period"),
    time_column="period",
    features=("units",),
    split=SplitSpec(strategy="random"),
)
DECLARED = SourceDeclaration(
    source_version="v1",
    preparation_revision="r1",
    units={"account": "id", "period": "UTC", "units": "count", "memo": "text", "optional": "count"},
)
OWNER = Expectations(
    dataset=SPEC,
    declaration=DECLARED,
    expected_rows=3,
    controls=(ControlTotal(column="units", expected="250"),),
)
TEXT = (
    "account,period,units,memo,optional\n"
    "10,2026-01-01T00:00:00Z,200,ok,9007199254740993\n"
    "2,2026-01-01T00:00:00Z,20,,\n"
    "10,2026-02-01T01:00:00+01:00,30,,7\n"
)


def source(root: Path, text: str = TEXT) -> FileSource:
    path = root / "PRIVATE.csv"
    path.write_text(text)
    return FileSource(path)


def freeze(root: Path, data: BatchSource, size: int = 1, key: str = "orders") -> SnapshotManifest:
    return intake.freeze_batches(root, data, DECLARED, OWNER, key, as_of=CUTOFF, batch_size=size)


def contents(directory: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in directory.iterdir()}


def legacy(store: SnapshotStore, data: FileSource) -> SnapshotManifest:
    return store.freeze(
        data, SPEC, "legacy", source_version="v1", preparation_revision="old", as_of=CUTOFF
    )


def test_legacy_inventory_before_rename(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path / "snapshots")
    rename = os.rename
    seen: list[tuple[object, ...]] = []

    def observe(src: Path, dst: Path) -> None:
        seen.append(store.snapshot_ids())
        seen.append(tuple(store.root.glob("*/manifest.json")))
        rename(src, dst)

    with patch("os.rename", observe):
        legacy(store, source(tmp_path))
    assert seen == [(), ()]
    old = store.root / ".snapshot-abandoned"
    old.mkdir()
    (old / "manifest.json").touch()
    assert store.snapshot_ids() == ("legacy",)
    with pytest.raises(FileNotFoundError) as error:
        store.load("absent")
    assert ".snapshot-" not in str(error.value)


@settings(max_examples=10, deadline=None)
@given(st.lists(st.sampled_from(["before", "after", "pass", "bad", "change"]), max_size=5))
@example(["before", "bad", "after", "change", "pass"])
def test_restart_sequences(faults: list[str]) -> None:
    with TemporaryDirectory() as folder:
        root = Path(folder)
        store = SnapshotStore(root / "snapshots")
        prior = legacy(store, source(root))
        baseline = contents(store.root / "legacy")
        saved = None
        rename = os.rename
        for fault in [*faults, "pass", "pass"]:
            data = source(root, TEXT + "PRIVATE\n" if fault == "bad" else TEXT)
            present = saved is not None
            if fault == "change" and present:
                data = source(root, TEXT.replace("ok", "other"))

            def observe(src: Path, dst: Path, action: str = fault) -> None:
                assert store.snapshot_ids() == ("legacy",)
                assert list(store.root.glob("*/manifest.json")) == [
                    store.root / "legacy/manifest.json"
                ]
                if action == "before":
                    raise OSError("PRIVATE")
                rename(src, dst)
                if action == "after":
                    raise OSError("PRIVATE")

            errors = (
                fault == "bad"
                or (fault == "change" and present)
                or (not present and fault in {"before", "after"})
            )
            with patch("os.rename", observe):
                if errors:
                    with pytest.raises(ValueError) as error:
                        freeze(root, data)
                    assert "PRIVATE" not in "".join(format_exception(error.value))
                else:
                    result = freeze(root, data, 2)
                    assert result == store.load("orders")[0]
            current = SnapshotStore(store.root)
            assert current.load("legacy")[0] == prior
            assert contents(store.root / "legacy") == baseline
            if present or fault not in {"bad", "before"}:
                assert current.snapshot_ids() == ("legacy", "orders")
                manifest, rows = current.load("orders")
                assert rows["account"].tolist() == [2, 10, 10]
                assert int(rows["optional"][1]) == 2**53 + 1
                assert manifest.logical_digest == prior.logical_digest
                pair = contents(current.root / "orders")
                assert set(pair) == {"data.parquet", "manifest.json"}
                if saved is not None:
                    assert saved == pair
                saved = pair
            else:
                assert current.snapshot_ids() == ("legacy",)
            assert not list(store.root.glob(".*"))


@pytest.mark.parametrize(
    "text",
    [
        TEXT.replace("02-01T01", "01-01T01"),
        TEXT.replace("02-01T01", "02-02T01"),
        TEXT + '10,"PRIVATE',
        TEXT.replace(",30,", ",31,"),
        TEXT.split("10,2026-02")[0],
    ],
)
def test_last_record_rejects_entire_input(tmp_path: Path, text: str) -> None:
    with pytest.raises(ValueError) as error:
        freeze(tmp_path, source(tmp_path, text))
    assert "PRIVATE" not in "".join(format_exception(error.value))
    assert not list((tmp_path / "snapshots").iterdir())
    assert freeze(tmp_path, source(tmp_path)).reference.row_count == 3


def test_close_failure_and_concurrent_writer(tmp_path: Path) -> None:
    entered, resume, closed = Event(), Event(), Event()
    good = source(tmp_path)

    class Broken:
        def batches(
            self, spec: DatasetSpec, *, batch_size: int
        ) -> Generator[pd.DataFrame, None, None]:
            try:
                yield from good.batches(spec, batch_size=batch_size)
                entered.set()
                assert resume.wait(10)
            finally:
                closed.set()
                raise OSError("PRIVATE")

    with ThreadPoolExecutor(1) as pool:
        attempt = pool.submit(freeze, tmp_path, Broken())
        try:
            assert entered.wait(10)
            assert SnapshotStore(tmp_path / "snapshots").snapshot_ids() == ()
            with pytest.raises(LockBusyError):
                freeze(tmp_path, good)
        finally:
            resume.set()
        with pytest.raises(ValueError) as error:
            attempt.result(timeout=10)
    assert closed.is_set() and error.value.__context__ is None
    assert "PRIVATE" not in "".join(format_exception(error.value))
    assert not list((tmp_path / "snapshots").iterdir())
    freeze(tmp_path, good)


def test_bounded_retries_recheck_bytes_and_lineage(tmp_path: Path) -> None:
    data = source(tmp_path)
    digest = table_digest(data.read(SPEC), SPEC)
    with (
        patch.object(FileSource, "read", side_effect=AssertionError),
        patch.object(SnapshotStore, "load", side_effect=AssertionError),
        patch("pandas.concat", side_effect=AssertionError),
        patch("pandas.read_parquet", side_effect=AssertionError),
    ):
        first = freeze(tmp_path, data)
        assert first.logical_digest == digest
        assert first.reference.preparation_revision == f"batch-v1:{OWNER.digest()}"
        assert first == freeze(tmp_path, data, 2)
        for cutoff in (CUTOFF + timedelta(seconds=1), CUTOFF.replace(tzinfo=None)):
            with pytest.raises(ValueError):
                intake.freeze_batches(tmp_path, data, DECLARED, OWNER, "orders", as_of=cutoff)
        with pytest.raises(ValueError):
            freeze(tmp_path, source(tmp_path, TEXT.replace("ok", "changed")))
        with pytest.raises(ValueError):
            freeze(tmp_path, source(tmp_path), key="../PRIVATE")
        path = tmp_path / "snapshots/orders/data.parquet"
        path.write_bytes(b"PRIVATE")
        with pytest.raises(ValueError):
            freeze(tmp_path, data)
        assert path.read_bytes() == b"PRIVATE"


def test_publication_requires_intact_saved_rows(tmp_path: Path) -> None:
    from ml_adapters.batch_snapshots import _Rows

    write = _Rows.write

    def damage(rows: _Rows, path: Path, size: int) -> None:
        write(rows, path, size)
        frame = pd.read_parquet(path)
        frame.loc[0, "memo"] = "PRIVATE"
        frame.to_parquet(path, index=False)

    data = source(tmp_path)
    with patch.object(_Rows, "write", damage), pytest.raises(ValueError):
        freeze(tmp_path, data)
    with patch("os.fsync", side_effect=OSError("PRIVATE")), pytest.raises(ValueError):
        freeze(tmp_path, data)
    store = SnapshotStore(tmp_path / "snapshots")
    assert not list(store.root.iterdir())
    freeze(tmp_path, data)
    with patch.object(Path, "iterdir", side_effect=PermissionError), pytest.raises(PermissionError):
        store.snapshot_ids()


def test_retry_checks_logical_values_even_when_file_hash_matches(tmp_path: Path) -> None:
    import json

    from ml_adapters.snapshots import sha256_file

    data = source(tmp_path)
    freeze(tmp_path, data)
    root = tmp_path / "snapshots/orders"
    manifest = root / "manifest.json"
    parquet = root / "data.parquet"
    changed = pd.read_parquet(parquet)
    changed.loc[0, "memo"] = "PRIVATE"
    changed.to_parquet(parquet, index=False)
    meta = json.loads(manifest.read_bytes())
    meta["reference"]["content_sha256"] = sha256_file(parquet)
    manifest.write_text(json.dumps(meta))
    before = contents(root)
    with pytest.raises(ValueError) as error:
        freeze(tmp_path, data)
    assert "PRIVATE" not in "".join(format_exception(error.value))
    assert contents(root) == before


def test_pinned_controls_and_empty_destination(tmp_path: Path) -> None:
    data = source(tmp_path)
    digest = table_digest(data.read(SPEC), SPEC)
    pinned = OWNER.model_copy(update={"logical_digest": digest})
    for size in (True, 0, -1):
        with pytest.raises(ValueError):
            freeze(tmp_path, data, size)
    changed = source(tmp_path, TEXT.replace(",200,", ",201,").replace(",30,", ",29,"))
    with pytest.raises(ValueError):
        intake.freeze_batches(tmp_path, changed, DECLARED, pinned, "orders", as_of=CUTOFF)
    root = tmp_path / "snapshots/orders"
    root.mkdir()
    with pytest.raises(ValueError):
        freeze(tmp_path, source(tmp_path))
    assert not list(root.iterdir())
    root.rmdir()
    freeze(tmp_path, data)
    with pytest.raises(ValueError, match="different data or lineage"):
        intake.freeze_batches(tmp_path, data, DECLARED, pinned, "orders", as_of=CUTOFF)
    assert root.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize(
    "name", ["__filename", "__fragment_index", "__batch_index", "__last_in_fragment"]
)
def test_legacy_arrow_reader_must_resolve_every_field(tmp_path: Path, name: str) -> None:
    spec = SPEC.model_copy(
        update={
            "columns": tuple(
                c.model_copy(update={"name": name}) if c.name == "memo" else c for c in SPEC.columns
            )
        }
    )
    units = dict(DECLARED.units)
    units[name] = units.pop("memo")
    declaration = DECLARED.model_copy(update={"units": units})
    owner = OWNER.model_copy(update={"declaration": declaration, "dataset": spec})
    data = source(tmp_path, TEXT.replace("memo", name))
    with pytest.raises(ValueError):
        intake.freeze_batches(tmp_path, data, declaration, owner, "orders", as_of=CUTOFF)
    assert not list((tmp_path / "snapshots").iterdir())


def test_writer_and_retry_limit_each_row_group_and_read_batch(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    data = source(tmp_path)
    observed = []
    batches = pq.ParquetFile.iter_batches

    def record(file: pq.ParquetFile, *, batch_size: int) -> Generator[object, None, None]:
        for batch in batches(file, batch_size=batch_size):
            observed.append((batch_size, batch.num_rows))
            yield batch

    with (
        patch.object(pq.ParquetFile, "read", side_effect=AssertionError),
        patch.object(pq.ParquetFile, "iter_batches", record),
    ):
        freeze(tmp_path, data, 2)
        freeze(tmp_path, data, 1)
    with pq.ParquetFile(tmp_path / "snapshots/orders/data.parquet") as file:
        sizes = [file.metadata.row_group(i).num_rows for i in range(file.num_row_groups)]
    assert sizes == [2, 1]
    assert observed == [(2, 2), (2, 1), (1, 1), (1, 1), (1, 1)]
