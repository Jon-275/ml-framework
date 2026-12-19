"""One source contract for the expense application's closed ledger and CSV."""

import csv
from datetime import UTC, datetime
from pathlib import Path
from traceback import format_exception
from typing import Any

import pandas as pd
import pytest
from examples.expense_source import ExpenseSource
from ml_adapters import FileSource, SnapshotStore
from ml_contracts import ColumnSpec, DatasetSpec, SplitSpec
from ml_contracts.intake import ControlTotal
from ml_delivery.intake import freeze_batches
from ml_framework.reconciliation import BatchSource, Expectations, SourceDeclaration, reconcile

CUTOFF = datetime(2026, 3, 6, tzinfo=UTC)
NAMES = ("center", "known_at", "actual", "invoice", "memo")
SPEC = DatasetSpec(
    dataset_id="close",
    columns=(
        ColumnSpec(name="center", dtype="string"),
        ColumnSpec(name="known_at", dtype="datetime"),
        ColumnSpec(name="actual", dtype="integer"),
        ColumnSpec(name="invoice", dtype="integer", nullable=True),
        ColumnSpec(name="memo", dtype="string", nullable=True),
    ),
    features=("actual",),
    primary_key=("center", "known_at"),
    time_column="known_at",
    split=SplitSpec(strategy="random"),
)
UNITS = dict(zip(NAMES, ("id", "UTC", "usd-cent", "id", "text"), strict=True))
PRODUCER = SourceDeclaration(source_version="close-1", preparation_revision="import-1", units=UNITS)
OWNER = Expectations(
    dataset=SPEC,
    declaration=SourceDeclaration(
        source_version="close-1", preparation_revision="import-1", units=UNITS
    ),
    expected_rows=4,
    controls=(ControlTotal(column="actual", expected="50000"),),
)
type Rows = tuple[tuple[str | None, ...], ...]
LEDGER: Rows = (
    ("west", "2026-03-05T12:00:00Z", "15000", None, "NA"),
    ("east", "2026-03-05T12:00:00Z", "13000", "8", "late invoice"),
    ("east", "2026-02-06T01:00:00+13:00", "10000", "9007199254740993", None),
    ("west", "2026-02-05T12:00:00Z", "12000", "7", None),
)


def adapter(root: Path, kind: str, rows: Rows) -> BatchSource:
    if kind == "expense":
        return ExpenseSource(rows)
    path = root / "PRIVATE.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows((NAMES, *rows))
    return FileSource(path)


@pytest.mark.parametrize("kind", ["expense", "csv"])
@pytest.mark.parametrize("size", [1, 2, 10])
def test_verified_rows_and_reordered_retry(tmp_path: Path, kind: str, size: int) -> None:
    data = adapter(tmp_path, kind, LEDGER)
    chunks = list(data.batches(SPEC, batch_size=size))
    assert [len(chunk) for chunk in chunks] == [
        len(LEDGER[i : i + size]) for i in range(0, 4, size)
    ]
    assert all(tuple(chunk.columns) == NAMES for chunk in chunks)
    assert (
        tuple(row for chunk in chunks for row in chunk.itertuples(index=False, name=None)) == LEDGER
    )
    checked = reconcile(data, PRODUCER, OWNER, batch_size=size)
    first = freeze_batches(tmp_path, data, PRODUCER, OWNER, "close", as_of=CUTOFF, batch_size=size)
    store = SnapshotStore(tmp_path / "snapshots")
    manifest, frame = store.load("close")
    assert first == manifest and manifest.logical_digest == checked.logical_digest
    assert frame["center"].tolist() == ["east", "east", "west", "west"]
    assert frame["actual"].tolist() == [10000, 13000, 12000, 15000]
    assert frame["known_at"].tolist() == [
        datetime(2026, m, 5, 12, tzinfo=UTC) for m in [2, 3, 2, 3]
    ]
    assert str(frame["known_at"].dt.tz) == "UTC"
    assert frame["invoice"].tolist()[:3] == [9007199254740993, 8, 7]
    assert pd.isna(frame["invoice"][3])
    assert frame["memo"].isna().tolist() == [True, False, True, False]
    assert frame["memo"].dropna().tolist() == ["late invoice", "NA"]
    frame.loc[0, "actual"] = 1
    assert checked.read(SPEC)["actual"][0] == 10000
    other = adapter(tmp_path, "csv" if kind == "expense" else "expense", LEDGER[::-1])
    assert (
        freeze_batches(tmp_path, other, PRODUCER, OWNER, "close", as_of=CUTOFF, batch_size=3)
        == first
    )
    pd.testing.assert_frame_equal(store.load("close")[1], checked.read(SPEC))


def safe(error: ValueError) -> None:
    assert "PRIVATE" not in "".join(format_exception(error))
    assert error.__cause__ is error.__context__ is None


@pytest.mark.parametrize("kind", ["expense", "csv"])
@pytest.mark.parametrize(
    "last",
    [
        ("west", "PRIVATE"),
        ("west", "2026-02-05T12:00:00", "12000", "7", "PRIVATE"),
        ("west", "2026-02-05T12:00:00Z", None, "7", "PRIVATE"),
        ("west", "2026-02-05T12:00:00Z", "12001", "7", "PRIVATE"),
        ("west", "2026-03-05T13:00:00+01:00", "12000", "7", "PRIVATE"),
    ],
)
def test_rejection_preserves_other_snapshots(
    tmp_path: Path,
    kind: str,
    last: tuple[str | None, ...],
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    good = adapter(tmp_path, kind, LEDGER)
    store = SnapshotStore(tmp_path / "snapshots")
    first = freeze_batches(tmp_path, good, PRODUCER, OWNER, "prior", as_of=CUTOFF)
    prior = store.root / "prior"
    saved = {p: p.read_bytes() for p in prior.iterdir()}
    broken = adapter(tmp_path, kind, (*LEDGER[:-1], last))
    if len(last) != len(NAMES):
        with pytest.raises(ValueError) as direct:
            list(broken.batches(SPEC, batch_size=1))
        safe(direct.value)
    with pytest.raises(ValueError) as read:
        reconcile(broken, PRODUCER, OWNER, batch_size=1)
    safe(read.value)
    for key in ("prior", "new"):
        with pytest.raises(ValueError) as failed:
            freeze_batches(tmp_path, broken, PRODUCER, OWNER, key, as_of=CUTOFF, batch_size=1)
        safe(failed.value)
    assert store.snapshot_ids() == ("prior",)
    assert saved == {p: p.read_bytes() for p in prior.iterdir()}
    assert store.load("prior")[0] == first
    assert "PRIVATE" not in str(capsys.readouterr()) + caplog.text
    fixed = adapter(tmp_path, kind, LEDGER)
    assert (
        freeze_batches(tmp_path, fixed, PRODUCER, OWNER, "new", as_of=CUTOFF).logical_digest
        == first.logical_digest
    )


def test_expense_source_hides_private_records_and_rejects_bad_layout() -> None:
    data = ExpenseSource((("PRIVATE",),))
    assert "PRIVATE" not in repr(data)
    with pytest.raises(ValueError) as error:
        list(data.batches(SPEC, batch_size=1))
    safe(error.value)


@pytest.mark.parametrize("kind", ["expense", "csv"])
def test_controls_do_not_replace_prior_digest(tmp_path: Path, kind: str) -> None:
    baseline = reconcile(adapter(tmp_path, kind, LEDGER), PRODUCER, OWNER)
    pinned = OWNER.model_copy(update={"logical_digest": baseline.logical_digest})
    changed = adapter(
        tmp_path,
        kind,
        (
            ("west", "2026-03-05T12:00:00Z", "14999", None, "NA"),
            ("east", "2026-03-05T12:00:00Z", "13001", "8", "late invoice"),
            *LEDGER[2:],
        ),
    )
    assert reconcile(changed, PRODUCER, OWNER).logical_digest != baseline.logical_digest
    with pytest.raises(ValueError, match="digest"):
        reconcile(changed, PRODUCER, pinned, batch_size=1)
    with pytest.raises(ValueError):
        freeze_batches(tmp_path, changed, PRODUCER, pinned, "revised", as_of=CUTOFF, batch_size=1)
    with pytest.raises(ValueError, match="count"):
        reconcile(adapter(tmp_path, kind, LEDGER[:-1]), PRODUCER, OWNER)
    assert SnapshotStore(tmp_path / "snapshots").snapshot_ids() == ()


def test_expense_layout_and_batch_size_are_checked_independently() -> None:
    good = ExpenseSource(LEDGER)
    for size in (0, -1, True):
        with pytest.raises(ValueError, match="positive integer"):
            list(good.batches(SPEC, batch_size=size))
    reordered = SPEC.model_copy(update={"columns": SPEC.columns[::-1]})
    with pytest.raises(ValueError, match="matching columns"):
        list(good.batches(reordered, batch_size=1))
    too_wide = ExpenseSource(((*LEDGER[0], "PRIVATE"),))
    with pytest.raises(ValueError) as error:
        list(too_wide.batches(SPEC, batch_size=1))
    safe(error.value)


@pytest.mark.parametrize(
    "records",
    [list(LEDGER), (list(LEDGER[0]),), (("west", "2026-03-05T12:00:00Z", 15000, None, "PRIVATE"),)],
    ids=["mutable-ledger", "mutable-row", "numeric-cell"],
)
def test_reject_untyped_application_input(records: Any) -> None:
    with pytest.raises(ValueError) as error:
        list(ExpenseSource(records).batches(SPEC, batch_size=1))
    safe(error.value)
