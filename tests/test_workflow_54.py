"""A new reader must reproduce the authorized frozen table and split exactly."""

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
from ml_delivery.demo import synthetic_dataset
from ml_framework.data import keys, normalize, split_dataset, table_digest


def test_ext_io(tmp_path: Path) -> None:
    """Reverse rows and batch order, then change an ID, key or value."""
    from ml_adapters.snapshots import ApprovedBatchSource, SnapshotStore

    spec, frame = synthetic_dataset(100)
    expected = split_dataset(normalize(frame, spec), spec)
    pin = table_digest(frame, spec)
    chunks = [("late", frame.iloc[:49:-1]), ("early", frame.iloc[49::-1])]
    live = True
    reads = []

    def reader() -> list[tuple[str, pd.DataFrame]]:
        reads.append(True)
        return chunks

    source = ApprovedBatchSource(reader, ("early", "late"), spec.digest(), pin, lambda: live)
    store = SnapshotStore(tmp_path / "snapshots")

    def freeze(name: str) -> str:
        return store.freeze(
            source,
            spec,
            name,
            source_version="v1",
            preparation_revision="a" * 64,
            as_of=datetime(2021, 1, 1, tzinfo=UTC),
        ).logical_digest

    assert freeze("case") == pin
    chunks.reverse()
    assert freeze("case") == pin
    saved, restored = store.load("case")
    actual = split_dataset(restored, spec)
    assert actual.digest == expected.digest and saved.logical_digest == pin
    for part in ("train", "validation", "test"):
        assert keys(getattr(actual, part), spec) == keys(getattr(expected, part), spec)
    early, late = chunks
    for invalid in (
        [early, late, late],
        [early],
        [early, ("late", early[1])],
        [early, ("late", late[1].assign(usage=0.0))],
        [early, ("wrong", late[1])],
    ):
        chunks[:] = invalid
        with pytest.raises(ValueError):
            freeze("broken")
    assert not (tmp_path / "snapshots/broken").exists()
    calls = len(reads)
    live = False
    with pytest.raises(PermissionError):
        source.read(spec)
    assert len(reads) == calls and store.load("case")[0] == saved
