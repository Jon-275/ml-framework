from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ml_adapters import DuckDBSource, FileSource, SnapshotStore, replace_source
from ml_delivery.demo import synthetic_dataset
from ml_framework import normalize, split_dataset, table_digest


def test_csv_database_and_parquet_have_identical_logical_rows(tmp_path: Path) -> None:
    """Csv database and parquet have identical logical rows."""
    spec, frame = synthetic_dataset(100)
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    database = tmp_path / "analytics.duckdb"
    replace_source(database, "accounts", frame.sample(frac=1, random_state=3), spec)
    csv = FileSource(path).read(spec)
    sql = DuckDBSource(database, "accounts").read(spec)
    assert table_digest(csv, spec) == table_digest(sql, spec) == table_digest(frame, spec)
    store = SnapshotStore(tmp_path / "snapshots")
    manifest = store.freeze(
        DuckDBSource(database, "accounts"),
        spec,
        "frozen-1",
        source_version="source-v1",
        preparation_revision="test-v1",
        as_of=datetime(2025, 1, 1, tzinfo=UTC),
    )
    loaded, preserved = store.load("frozen-1")
    assert manifest.digest() == loaded.digest()
    assert table_digest(preserved, spec) == table_digest(sql, spec)
    changed = frame.copy()
    changed.loc[changed.index == 0, "usage"] += 10
    replace_source(database, "accounts", changed, spec)
    assert store.load("frozen-1")[0].logical_digest == manifest.logical_digest
    assert store.load("frozen-1")[1]["usage"][0] == frame["usage"][0]
    with pytest.raises(ValueError, match="different data"):
        store.freeze(
            DuckDBSource(database, "accounts"),
            spec,
            "frozen-1",
            source_version="source-v1",
            preparation_revision="test-v1",
            as_of=datetime(2025, 1, 1, tzinfo=UTC),
        )


def test_snapshot_replay_detects_changed_bytes(demo_workspace: tuple[Path, dict[str, str]]) -> None:
    root, prepared = demo_workspace
    path = root / "snapshots" / prepared["csv_snapshot"] / "data.parquet"
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="bytes"):
        SnapshotStore(root / "snapshots").load(prepared["csv_snapshot"])


@pytest.mark.parametrize(
    "problem",
    ["duplicate", "null_key", "infinite", "fractional_id", "extra", "missing", "naive_timestamp"],
)
def test_invalid_rows_fail(problem: str) -> None:
    spec, frame = synthetic_dataset(100)
    if problem == "duplicate":
        frame = pd.concat([frame, frame.iloc[:1]], ignore_index=True)
    elif problem == "null_key":
        frame["account_id"] = frame["account_id"].astype(object)
        frame.loc[0, "account_id"] = None
    elif problem == "infinite":
        frame.loc[0, "usage"] = np.inf
    elif problem == "fractional_id":
        frame["account_id"] = frame["account_id"].astype(float)
        frame.loc[0, "account_id"] = 1.5
    elif problem == "extra":
        frame["extra"] = 1
    elif problem == "missing":
        frame = frame.drop(columns="usage")
    elif problem == "naive_timestamp":
        frame["observed_at"] = frame["observed_at"].dt.tz_localize(None)
    with pytest.raises(ValueError):
        normalize(frame, spec)


def test_split_is_order_independent_and_temporal_groups_do_not_overlap() -> None:
    spec, frame = synthetic_dataset(100)
    original = split_dataset(frame, spec)
    shuffled = split_dataset(frame.sample(frac=1, random_state=9), spec)
    assert original.digest == shuffled.digest
    assert set(original.train.account_id).isdisjoint(original.validation.account_id)
    assert set(original.train.account_id).isdisjoint(original.test.account_id)
    data = spec.model_dump(mode="json")
    data["split"]["strategy"] = "temporal"
    temporal = type(spec).model_validate_json(__import__("json").dumps(data))
    split = split_dataset(frame, temporal)
    assert split.train.observed_at.max() < split.validation.observed_at.min()
    assert split.validation.observed_at.max() < split.test.observed_at.min()


def test_entity_split_keeps_group_members_together() -> None:
    import json

    spec, frame = synthetic_dataset(100)
    data = spec.model_dump(mode="json")
    data["entity_columns"] = ["segment"]
    data["split"].update(strategy="entity", validation_fraction=0.2, test_fraction=0.2)
    # Need at least four training/split groups, not the three demo categories.
    frame["segment"] = [f"group-{i % 10}" for i in range(len(frame))]
    spec = type(spec).model_validate_json(json.dumps(data))
    split = split_dataset(frame, spec)
    assert set(split.train.segment).isdisjoint(split.validation.segment)
    assert set(split.train.segment).isdisjoint(split.test.segment)


def test_source_rejects_identifier_injection(tmp_path: Path) -> None:
    spec, frame = synthetic_dataset(100)
    with pytest.raises(ValueError, match="identifier"):
        replace_source(tmp_path / "db", "accounts; DROP TABLE accounts", frame, spec)


def test_submicrosecond_times_cannot_alias_in_canonical_digest() -> None:
    """Submicrosecond times cannot alias in canonical digest."""
    spec, frame = synthetic_dataset(100)
    frame["observed_at"] = frame["observed_at"].astype("datetime64[ns, UTC]")
    frame.loc[frame.index == 0, "observed_at"] += pd.Timedelta(nanoseconds=1)
    with pytest.raises(ValueError, match="microseconds"):
        normalize(frame, spec)


def _segment_extra_field(line: str) -> str:
    """An unquoted comma inside the segment value."""
    return line.replace(",north,", ",north, east,")


def _drop_last_field(line: str) -> str:
    """A record one field short."""
    return line.rsplit(",", 1)[0]


@pytest.mark.parametrize(
    ("edit", "row"),
    [
        # An unquoted comma in the first data row made pandas read the first
        # column as the index and shift every value one column left.
        (_segment_extra_field, 2),
        # A short row was padded with a missing value.
        (_drop_last_field, 3),
    ],
)
def test_csv_source_rejects_a_ragged_row_with_its_row_number(
    tmp_path: Path, edit: Callable[[str], str], row: int
) -> None:
    """INT-13: a CSV snapshot source never shifts or pads a row."""
    spec, frame = synthetic_dataset(50)
    frame.loc[0, "segment"] = "north"
    lines = frame.to_csv(index=False).splitlines()
    lines[row - 1] = edit(lines[row - 1])
    path = tmp_path / "data.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=rf"row {row}: .*\[CSV_FIELD_COUNT\]"):
        FileSource(path).read(spec)


def test_csv_source_reads_quoted_values_bom_and_crlf(tmp_path: Path) -> None:
    """Csv source reads quoted values bom and crlf."""
    spec, frame = synthetic_dataset(50)
    frame.loc[0, "segment"] = 'north, "east"\nzone'
    path = tmp_path / "data.csv"
    path.write_bytes(b"\xef\xbb\xbf" + frame.to_csv(index=False, lineterminator="\r\n").encode())
    assert table_digest(FileSource(path).read(spec), spec) == table_digest(frame, spec)


def test_csv_source_rejects_undeclared_encoding(tmp_path: Path) -> None:
    """Csv source rejects undeclared encoding."""
    spec, frame = synthetic_dataset(50)
    frame.loc[0, "segment"] = "Zürich"
    path = tmp_path / "data.csv"
    path.write_bytes(frame.to_csv(index=False).encode("cp1252"))
    with pytest.raises(ValueError, match="CSV_ENCODING"):
        FileSource(path).read(spec)


def test_duckdb_keyword_table_round_trip(tmp_path: Path) -> None:
    """Binding a table name preserves quoted names and the single-table contract."""
    spec, frame = synthetic_dataset(100)
    database = tmp_path / "source.duckdb"
    replace_source(database, "order", frame, spec)
    actual = DuckDBSource(database, "order").read(spec)
    assert table_digest(actual, spec) == table_digest(frame, spec)
    with pytest.raises(ValueError, match="invalid SQL identifier"):
        DuckDBSource(database, "main.order").read(spec)
