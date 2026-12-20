"""Reconcile independent controls across two physical representations."""

from collections.abc import Generator
from datetime import UTC, datetime
from decimal import localcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from traceback import format_exception

import pandas as pd
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from ml_adapters import DuckDBSource, FileSource
from ml_adapters.duckdb_store import connect_duckdb
from ml_adapters.snapshots import SnapshotStore
from ml_contracts import ColumnSpec, DatasetSpec, SplitSpec
from ml_contracts.intake import ControlTotal
from ml_delivery.intake import freeze_batches
from ml_framework.data import keys, table_digest
from ml_framework.reconciliation import Expectations, SourceDeclaration, reconcile

HEADER = "account,period,cents,quantity,memo\n"
ROWS = (
    "002,2026-01-01T00:00:00Z,200,0.1,\n"
    "001,2026-01-01T01:00:00+01:00,-15,0.2,A\n"
    "001,2026-02-01T00:00:00Z,65,-0.1,B\n"
)
SPEC = DatasetSpec(
    dataset_id="orders",
    columns=(
        ColumnSpec(name="account", dtype="string"),
        ColumnSpec(name="period", dtype="datetime"),
        ColumnSpec(name="cents", dtype="integer"),
        ColumnSpec(name="quantity", dtype="float"),
        ColumnSpec(name="memo", dtype="string", nullable=True),
    ),
    features=("quantity",),
    primary_key=("account", "period"),
    split=SplitSpec(strategy="random"),
)
UNITS = dict(account="id", period="UTC", cents="usd-cent", quantity="kg", memo="text")
DECLARED = SourceDeclaration(source_version="v1", preparation_revision="clean-1", units=UNITS)
DIGEST = "bbc690906532a0b133db46773ed347d53f645f0ff458ec1a158cd05bb384ff5c"
EXPECTED = Expectations(
    dataset=SPEC,
    declaration=SourceDeclaration(source_version="v1", preparation_revision="clean-1", units=UNITS),
    expected_rows=3,
    controls=(
        ControlTotal(column="cents", expected="250"),
        ControlTotal(column="quantity", expected="0.2"),
    ),
    logical_digest=DIGEST,
)


def source(root: Path, text: str = HEADER + ROWS) -> FileSource:
    path = root / "PRIVATE.csv"
    path.write_text(text)
    return FileSource(path)


@pytest.mark.parametrize("size", [1, 2, 10])
def test_independent_sql_and_csv_match_legacy_digest(tmp_path: Path, size: int) -> None:
    database = tmp_path / "source.db"
    with connect_duckdb(database) as db:
        db.execute("""CREATE TABLE orders(account VARCHAR, period TIMESTAMPTZ, cents BIGINT,
                      quantity DECIMAL(10,2), memo VARCHAR)""")
        db.execute("""INSERT INTO orders VALUES
               ('001', '2026-02-01 00:00:00+00', 65, -0.1, 'B'),
               ('002', '2026-01-01 00:00:00+00', 200, 0.1, NULL),
               ('001', '2026-01-01 00:00:00+00', -15, 0.2, 'A')""")
    csv = source(tmp_path)
    legacy = csv.read(SPEC)
    assert table_digest(legacy, SPEC) == DIGEST
    original = None
    for adapter in (csv, DuckDBSource(database, "orders")):
        snapshot = freeze_batches(
            tmp_path,
            adapter,
            DECLARED,
            EXPECTED,
            "orders",
            as_of=datetime(2026, 3, 1, tzinfo=UTC),
            batch_size=size,
        )
        assert snapshot.logical_digest == DIGEST
        if original is not None:
            assert snapshot == original
        else:
            original = snapshot
        manifest, readback = SnapshotStore(tmp_path / "snapshots").load("orders")
        assert manifest == snapshot
        pd.testing.assert_frame_equal(readback, legacy)
        with localcontext() as ctx:
            ctx.prec = 1
            result = reconcile(adapter, DECLARED, EXPECTED, batch_size=size)
        assert result.logical_digest == DIGEST and result.rows == 3
        assert result.expectations_digest == EXPECTED.digest()
        frame = result.read(SPEC)
        pd.testing.assert_frame_equal(frame, legacy)
        assert keys(frame, SPEC) == keys(legacy, SPEC)
        frame.loc[0, "cents"] = 1
        assert result.read(SPEC).loc[0, "cents"] == -15
        with pytest.raises(ValueError):
            result.read(SPEC.model_copy(update={"dataset_id": "changed"}))
    csv.path.unlink()
    assert reconcile(DuckDBSource(database, "orders"), DECLARED, EXPECTED).rows == 3


@pytest.mark.parametrize(
    "fault",
    [
        {"source_version": "v2"},
        {"preparation_revision": "clean-2"},
        {"units": UNITS | {"quantity": "lb"}},
        {"units": {"quantity": "kg"}},
        {"units": UNITS | {"extra": "kg"}},
    ],
)
def test_reject_changed_declaration(tmp_path: Path, fault: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        reconcile(source(tmp_path), DECLARED.model_copy(update=fault), EXPECTED)


@pytest.mark.parametrize(
    "rows",
    [
        "",
        ROWS.splitlines()[0] + "\n",
        ROWS + ROWS,
        ROWS + "PRIVATE,broken\n",
        ROWS.replace("2026-02-01", "2026-01-01"),
        ROWS.replace("002,", " ,"),
        ROWS.replace(",200,", ",201,"),
        ROWS.replace(",65,", ",,"),
        ROWS.replace("0.2,A", "0.20000000000000000001,A"),
        ROWS.replace("0.1,B", "1e-999999,B"),
        ROWS.replace("0.2,A", "NaN,A"),
        ROWS.replace("00:00:00Z", "00:00:00.0000000001Z"),
        ROWS.replace(",200,", ",201,").replace(",65,", ",64,"),
        ROWS.replace("002,", "003,"),
    ],
)
def test_bad_or_incomplete_batches_never_return_success(tmp_path: Path, rows: str) -> None:
    with pytest.raises(ValueError):
        reconcile(source(tmp_path, HEADER + rows), DECLARED, EXPECTED, batch_size=1)


def test_exact_large_totals(tmp_path: Path) -> None:
    high = 2**63 - 1
    text = ROWS.replace(",200,", f",{high},").replace(",65,", f",{high},")
    expected = EXPECTED.model_copy(
        update={
            "controls": (ControlTotal(column="cents", expected=str(2 * high - 15)),),
            "logical_digest": None,
        }
    )
    result = reconcile(source(tmp_path, HEADER + text), DECLARED, expected)
    assert list(result.read(SPEC)["cents"]) == [-15, high, high]


def test_redact_input_failures_and_close_source(tmp_path: Path) -> None:
    closed = []

    class Broken:
        def batches(
            self, spec: DatasetSpec, *, batch_size: int
        ) -> Generator[pd.DataFrame, None, None]:
            try:
                yield from source(tmp_path).batches(spec, batch_size=batch_size)
                raise OSError("PRIVATE")
            finally:
                closed.append(True)

    for adapter in (
        Broken(),
        DuckDBSource(tmp_path / "PRIVATE.db", "PRIVATE"),
        FileSource(tmp_path / "PRIVATE-missing.csv"),
    ):
        with pytest.raises(ValueError) as error:
            reconcile(adapter, DECLARED, EXPECTED, batch_size=1)
        assert "PRIVATE" not in "".join(format_exception(error.value))
        assert error.value.__cause__ is error.value.__context__ is None
    assert closed == [True]
    for text in (HEADER + ROWS.replace("200", "PRIVATE"), "PRIVATE,PRIVATE\n1,2\n"):
        with pytest.raises(ValueError) as error:
            reconcile(source(tmp_path, text), DECLARED, EXPECTED)
        assert "PRIVATE" not in "".join(format_exception(error.value))
        assert error.value.__context__ is None
    assert reconcile(source(tmp_path), DECLARED, EXPECTED).logical_digest == DIGEST


def test_totals_alone_do_not_bind_a_key(tmp_path: Path) -> None:
    changed = source(tmp_path, HEADER + ROWS.replace("002,", "003,"))
    check_totals = EXPECTED.model_copy(update={"logical_digest": None})
    assert reconcile(changed, DECLARED, check_totals).logical_digest != DIGEST
    with pytest.raises(ValueError, match="digest mismatch"):
        reconcile(changed, DECLARED, EXPECTED)


@pytest.mark.parametrize("value", [0, -1, True])
def test_positive_size_and_count_are_strict(tmp_path: Path, value: int) -> None:
    with pytest.raises(ValueError):
        reconcile(source(tmp_path), DECLARED, EXPECTED, batch_size=value)
    with pytest.raises(ValueError):
        reconcile(source(tmp_path), DECLARED, EXPECTED.model_copy(update={"expected_rows": value}))


def test_controls_use_raw_decimals_before_float_conversion(tmp_path: Path) -> None:
    db_path = tmp_path / "raw.db"
    with connect_duckdb(db_path) as db:
        db.execute("""CREATE TABLE orders AS SELECT '001' AS account,
            TIMESTAMPTZ '2026-01-01 00:00:00+00' AS period, 1 AS cents,
            9007199254740993.01::DECIMAL(20,2) AS quantity, NULL::VARCHAR AS memo""")
    exact = EXPECTED.model_copy(
        update={
            "controls": (ControlTotal(column="quantity", expected="9007199254740993.01"),),
            "expected_rows": 1,
            "logical_digest": None,
        }
    )
    with pytest.raises(ValueError, match="loses precision"):
        reconcile(DuckDBSource(db_path, "orders"), DECLARED, exact)


def test_global_checks_do_not_depend_on_a_saved_digest(tmp_path: Path) -> None:
    expected = EXPECTED.model_copy(update={"logical_digest": None})
    for bad in (
        ROWS.replace("2026-02-01", "2026-01-01"),
        ROWS.replace(",65,", ",66,"),
        ROWS.replace(",65,", ",,"),
        ROWS.replace("00:00:00Z", "00:00:00.0000000001Z"),
        ROWS.replace("002,", " ,"),
        ROWS + "bad\n",
        ROWS.replace("0.2,A", "0.20000000000000000001,A"),
    ):
        with pytest.raises(ValueError):
            reconcile(source(tmp_path, HEADER + bad), DECLARED, expected, batch_size=1)
    for controls in ((), (EXPECTED.controls[0],) * 2, (ControlTotal(column="memo", expected="0"),)):
        with pytest.raises(ValueError):
            reconcile(
                source(tmp_path), DECLARED, expected.model_copy(update={"controls": controls})
            )


def test_large_nullable_integer_and_unopened_source(tmp_path: Path) -> None:
    spec = SPEC.model_copy(
        update={
            "columns": (*SPEC.columns[:-1], ColumnSpec(name="memo", dtype="integer", nullable=True))
        }
    )
    exp = EXPECTED.model_copy(update={"dataset": spec, "logical_digest": None})
    csv = source(
        tmp_path, HEADER + ROWS.replace(",A\n", ",9007199254740993\n").replace(",B\n", ",-42\n")
    )
    result = reconcile(csv, DECLARED, exp, batch_size=2)
    csv.path.unlink()
    frame = result.read(spec)
    assert frame.loc[0, "memo"] == 9007199254740993 and frame["memo"].isna().iloc[2]


@pytest.mark.parametrize("sql", [False, True])
def test_nullable_integer_change_cannot_reuse_digest(tmp_path: Path, sql: bool) -> None:
    spec = SPEC.model_copy(
        update={
            "columns": (*SPEC.columns[:-1], ColumnSpec(name="memo", dtype="integer", nullable=True))
        }
    )
    exp = EXPECTED.model_copy(update={"dataset": spec, "logical_digest": None})

    def input_rows(value: int) -> DuckDBSource | FileSource:
        if not sql:
            text = ROWS.replace(",A\n", f",{value}\n").replace(",B\n", ",9007199254740994\n")
            return source(tmp_path, HEADER + text)
        path = tmp_path / "data.db"
        with connect_duckdb(path) as db:
            db.execute(
                """CREATE OR REPLACE TABLE orders AS SELECT * FROM (VALUES
                ('002', TIMESTAMPTZ '2026-01-01 00:00:00+00', 200, 0.1, NULL::BIGINT),
                ('001', TIMESTAMPTZ '2026-01-01 00:00:00+00', -15, 0.2, ?::BIGINT),
                ('001', TIMESTAMPTZ '2026-02-01 00:00:00+00', 65, -0.1, 9007199254740994)
                ) AS t(account,period,cents,quantity,memo)""",
                [value],
            )
        return DuckDBSource(path, "orders")

    prior = reconcile(input_rows(2**53), DECLARED, exp)
    changed = input_rows(2**53 + 1)
    pinned = exp.model_copy(update={"logical_digest": prior.logical_digest})
    with pytest.raises(ValueError, match="digest mismatch"):
        reconcile(changed, DECLARED, pinned, batch_size=1)
    for size in (1, 3):
        result = reconcile(changed, DECLARED, exp, batch_size=size)
        assert result.read(spec).loc[0, "memo"] == 2**53 + 1


def test_redact_errors_from_conversion_and_external_adapter(tmp_path: Path) -> None:
    import sqlite3

    csv = source(tmp_path, HEADER + ROWS.replace("001,", "PRIVATE,").replace("002,", "2,"))
    exp = EXPECTED.model_copy(update={"logical_digest": None})
    result = reconcile(csv, DECLARED, exp)
    wrong = SPEC.model_copy(
        update={"columns": (ColumnSpec(name="account", dtype="integer"), *SPEC.columns[1:])}
    )
    with pytest.raises(ValueError) as mismatch:
        result.read(wrong)
    assert "PRIVATE" not in "".join(format_exception(mismatch.value))

    class Failed:
        def batches(
            self, spec: DatasetSpec, *, batch_size: int
        ) -> Generator[pd.DataFrame, None, None]:
            yield from csv.batches(spec, batch_size=batch_size)
            raise sqlite3.OperationalError("PRIVATE")

    with pytest.raises(ValueError) as failed:
        reconcile(Failed(), DECLARED, exp)
    assert "PRIVATE" not in "".join(format_exception(failed.value))
    assert failed.value.__context__ is None


def test_binary_float_cannot_pass_as_exact_decimal(tmp_path: Path) -> None:
    import numpy as np

    class FloatSource:
        def batches(
            self, spec: DatasetSpec, *, batch_size: int
        ) -> Generator[pd.DataFrame, None, None]:
            for frame in source(tmp_path).batches(spec, batch_size=batch_size):
                frame.loc[0, "quantity"] = np.float32("0.1")
                yield frame

    with pytest.raises(ValueError, match="exact values"):
        reconcile(FloatSource(), DECLARED, EXPECTED.model_copy(update={"logical_digest": None}))


def test_missing_feature_and_control_rules(tmp_path: Path) -> None:
    from ml_contracts import FeatureSchema, FeatureSpec

    schema = FeatureSchema(
        schema_id="fields",
        entity_key="account",
        event_time="period",
        features=(FeatureSpec(name="quantity", dtype="float", missing="keep", unit="kg"),),
    )
    spec = DatasetSpec.from_feature_schema(
        schema,
        dataset_id="orders",
        time_column=None,
        columns=(ColumnSpec(name="cents", dtype="integer"),),
        split=SplitSpec(strategy="random"),
    )
    units = {"account": "id", "cents": "usd-cent", "quantity": "kg"}
    d = SourceDeclaration(source_version="x", preparation_revision="r1", units=units)
    expected = Expectations(
        dataset=spec,
        declaration=d,
        expected_rows=2,
        controls=(ControlTotal(column="cents", expected="3"),),
    )
    good = source(tmp_path, "account,cents,quantity\n001,1,   \n002,2,1.3\n")
    assert reconcile(good, d, expected, batch_size=1).logical_digest == table_digest(
        good.read(spec), spec
    )
    for missing in ("   ", ""):
        bad = source(tmp_path, f"account,cents,quantity\n001,1,{missing}\n002,2,1.3\n")
        with pytest.raises(ValueError, match="missing control"):
            reconcile(
                bad,
                d,
                expected.model_copy(
                    update={"controls": (ControlTotal(column="quantity", expected="1.3"),)}
                ),
            )
    wrong = d.model_copy(update={"units": units | {"quantity": "lb"}})
    with pytest.raises(ValueError, match="feature schema"):
        Expectations.model_validate(expected.model_copy(update={"declaration": wrong}))
    local = DECLARED.model_copy(update={"units": UNITS | {"period": "local"}})
    with pytest.raises(ValueError, match="UTC"):
        Expectations.model_validate(EXPECTED.model_copy(update={"declaration": local}))


def test_batch_and_final_row_count_must_match(tmp_path: Path) -> None:
    csv = source(tmp_path)

    class Oversized:
        def batches(
            self, spec: DatasetSpec, *, batch_size: int
        ) -> Generator[pd.DataFrame, None, None]:
            yield from csv.batches(spec, batch_size=batch_size + 1)

    with pytest.raises(ValueError, match="batch size"):
        reconcile(Oversized(), DECLARED, EXPECTED, batch_size=1)
    with pytest.raises(ValueError, match="count mismatch"):
        reconcile(csv, DECLARED, EXPECTED.model_copy(update={"expected_rows": 4}))


def test_csv_rewritten_midstream_cannot_pass_as_one_revision(tmp_path: Path) -> None:
    first = HEADER + ROWS.replace(",A\n", ",A\n" + "\n" * 160000).replace(",65,", ",66,")
    second = first.replace(",200,", ",201,").replace(",66,", ",65,")
    csv = source(tmp_path, first)

    class Rewritten:
        def batches(
            self, spec: DatasetSpec, *, batch_size: int
        ) -> Generator[pd.DataFrame, None, None]:
            for index, frame in enumerate(csv.batches(spec, batch_size=batch_size)):
                yield frame
                if not index:
                    csv.path.write_text(second)

    with pytest.raises(ValueError):
        reconcile(Rewritten(), DECLARED, EXPECTED, batch_size=1)
    assert reconcile(source(tmp_path), DECLARED, EXPECTED).logical_digest == DIGEST


LEDGER = DatasetSpec(
    dataset_id="ledger",
    columns=(
        ColumnSpec(name="id", dtype="integer"),
        ColumnSpec(name="cents", dtype="integer", nullable=True),
    ),
    primary_key=("id",),
    features=("cents",),
    split=SplitSpec(strategy="random"),
)
REVISION = SourceDeclaration(
    source_version="v1", preparation_revision="extract", units={"id": "id", "cents": "usd-cent"}
)
AS_OF = datetime(2026, 1, 1, tzinfo=UTC)
IDS = (-(2**63), -(2**53) - 1, -(2**53), 2**53, 2**53 + 1, 2**63 - 1)


def ledger_sources(
    root: Path, ids: tuple[int, ...], scale: int
) -> tuple[FileSource, DuckDBSource, FileSource]:
    """Write independently typed sources, including Parquet without pandas metadata."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = [(key, key if key != 2**53 else None) for key in reversed(ids)]
    csv = source(root, "id,cents\n" + "".join(f"{k},{'' if v is None else v}\n" for k, v in rows))
    sql = DuckDBSource(root / "ledger.db", "ledger")
    with connect_duckdb(sql.database) as db:
        db.execute(f"CREATE TABLE ledger (id DECIMAL(22,{scale}), cents BIGINT)")
        db.executemany("INSERT INTO ledger VALUES (?, ?)", rows)
    parquet = FileSource(root / "ledger.parquet")
    pq.write_table(
        pa.table({"id": [key for key, _ in rows], "cents": [v for _, v in rows]}),
        parquet.path,
        row_group_size=2,
    )
    return csv, sql, parquet


@pytest.mark.parametrize("kind", ["csv", "sql", "scaled", "parquet"])
def test_exact_source_keys_and_nullable_cents_survive_reload(tmp_path: Path, kind: str) -> None:
    csv, sql, parquet = ledger_sources(tmp_path, IDS, 2 if kind == "scaled" else 0)
    adapter = csv if kind == "csv" else parquet if kind == "parquet" else sql
    expected = csv.read(LEDGER)
    assert keys(expected, LEDGER) == [f"[{key}]" for key in IDS]
    assert expected["cents"].to_list() == [v if v != 2**53 else pd.NA for v in IDS]
    controls = Expectations(
        dataset=LEDGER,
        declaration=REVISION,
        expected_rows=len(IDS),
        controls=(ControlTotal(column="id", expected="-1"),),
        logical_digest=table_digest(expected, LEDGER),
    )
    store = SnapshotStore(tmp_path / "snapshots")
    pd.testing.assert_frame_equal(adapter.read(LEDGER), expected)
    direct = store.freeze(
        adapter, LEDGER, "direct", source_version="v1", preparation_revision="extract", as_of=AS_OF
    )
    assert direct.logical_digest == controls.logical_digest
    pd.testing.assert_frame_equal(store.load("direct")[1], expected)
    for size in (1, 4, 20):
        checked = reconcile(adapter, REVISION, controls, batch_size=size)
        pd.testing.assert_frame_equal(checked.read(LEDGER), expected)
        frozen = freeze_batches(
            tmp_path, adapter, REVISION, controls, "checked", as_of=AS_OF, batch_size=size
        )
        manifest, actual = store.load("checked")
        assert manifest == frozen and manifest.logical_digest == direct.logical_digest
        pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize(
    "value", ["9007199254740993.1", "9223372036854775808", "-9223372036854775809"]
)
def test_invalid_decimal_cannot_publish(tmp_path: Path, value: str) -> None:
    sql = DuckDBSource(tmp_path / "ledger.db", "ledger")
    parquet = FileSource(tmp_path / "ledger.parquet")
    with connect_duckdb(sql.database) as db:
        db.execute("CREATE TABLE ledger AS SELECT ?::DECIMAL(22,1) AS id, 250 AS cents", [value])
        db.execute("COPY ledger TO ? (FORMAT PARQUET)", [str(parquet.path)])
    store = SnapshotStore(tmp_path / "snapshots")
    for adapter in (sql, parquet):
        with pytest.raises(ValueError):
            store.freeze(
                adapter, LEDGER, "bad", source_version="v1", preparation_revision="r", as_of=AS_OF
            )
        assert store.snapshot_ids() == ()


def test_duckdb_direct_read_cannot_follow_external_views(tmp_path: Path) -> None:
    _, sql, parquet = ledger_sources(tmp_path, (1,), 0)
    with connect_duckdb(sql.database) as db:
        db.read_parquet(str(parquet.path)).create_view("external_ledger")
    view = DuckDBSource(sql.database, "external_ledger")
    with pytest.raises(ValueError) as failed:
        view.read(LEDGER)
    assert str(parquet.path) not in "".join(format_exception(failed.value))


def test_parquet_revision_change_invalidates_all_batches(tmp_path: Path) -> None:
    _, _, parquet = ledger_sources(tmp_path, IDS, 0)
    batches = parquet.batches(LEDGER, batch_size=1)
    assert len(next(batches)) == 1
    with parquet.path.open("ab") as stream:
        stream.write(b"PRIVATE")
    with pytest.raises(ValueError) as failed:
        list(batches)
    assert "PRIVATE" not in "".join(format_exception(failed.value))
    with pytest.raises(ValueError) as malformed:
        parquet.read(LEDGER)
    assert str(parquet.path) not in "".join(format_exception(malformed.value))


def test_single_decimal_key_never_reuses_adjacent_snapshot(tmp_path: Path) -> None:
    sql = DuckDBSource(tmp_path / "ledger.db", "ledger")
    store = SnapshotStore(tmp_path / "snapshots")

    def freeze(key: int) -> None:
        with connect_duckdb(sql.database) as db:
            db.execute(
                "CREATE OR REPLACE TABLE ledger AS SELECT ?::DECIMAL(18,0) AS id, 250 AS cents",
                [key],
            )
        store.freeze(
            sql, LEDGER, "prior", source_version="v1", preparation_revision="r", as_of=AS_OF
        )

    freeze(2**53 + 1)
    with pytest.raises(ValueError, match="different data"):
        freeze(2**53)
    freeze(2**53 + 1)
    assert keys(store.load("prior")[1], LEDGER) == ["[9007199254740993]"]


@pytest.mark.parametrize("count", [0, 65537])
def test_direct_arrow_reads_reject_empty_and_cross_batch_duplicates(
    tmp_path: Path, count: int
) -> None:
    sql = DuckDBSource(tmp_path / "ledger.db", "ledger")
    parquet = FileSource(tmp_path / "ledger.parquet")
    with connect_duckdb(sql.database) as db:
        db.execute(
            """CREATE TABLE ledger AS
            SELECT (i % 65536)::DECIMAL(18,0) AS id, i AS cents FROM range(?) t(i)""",
            [count],
        )
        db.execute("COPY ledger TO ? (FORMAT PARQUET)", [str(parquet.path)])
    for adapter in (sql, parquet):
        with pytest.raises(ValueError, match="duplicate primary key" if count else "empty dataset"):
            adapter.read(LEDGER)


@settings(max_examples=8, deadline=None)
@given(st.lists(st.sampled_from(["good", "changed", "corrupt"]), max_size=5))
@example(["corrupt", "good", "changed", "corrupt"])
def test_parquet_retries_bind_exact_keys_after_read_failures(attempts: list[str]) -> None:
    with TemporaryDirectory() as folder:
        root = Path(folder)
        csv, _, parquet = ledger_sources(root, (2**53 + 1,), 0)
        expected = csv.read(LEDGER)
        original = parquet.path.read_bytes()
        changed = expected.copy()
        changed.loc[0, "id"] = 2**53
        changed.to_parquet(parquet.path, index=False)
        payload = {"good": original, "corrupt": b"PRIVATE", "changed": parquet.path.read_bytes()}
        store = SnapshotStore(root / "snapshots")
        controls = Expectations(
            dataset=LEDGER,
            declaration=REVISION,
            expected_rows=1,
            controls=(ControlTotal(column="cents", expected=str(2**53 + 1)),),
            logical_digest=table_digest(expected, LEDGER),
        )
        saved = None
        for attempt in [*attempts, "good", "good"]:
            parquet.path.write_bytes(payload[attempt])
            if attempt == "good":
                result = freeze_batches(root, parquet, REVISION, controls, "one", as_of=AS_OF)
                if saved is None:
                    saved = result
                assert result == saved
            else:
                with pytest.raises(ValueError):
                    freeze_batches(root, parquet, REVISION, controls, "one", as_of=AS_OF)
            if saved is None:
                assert store.snapshot_ids() == ()
            else:
                manifest, frame = store.load("one")
                assert manifest == saved
                pd.testing.assert_frame_equal(frame, expected)


def test_external_parquet_requires_declared_physical_columns(tmp_path: Path) -> None:
    """A producer's saved index must never hide an undeclared physical field."""
    csv, _, parquet = ledger_sources(tmp_path, IDS, 0)
    source = csv.read(LEDGER)
    indexed = source.set_index(pd.Index(range(5, 5 + len(source)), name="offset"))
    indexed.to_parquet(parquet.path, index=True)
    with pytest.raises(ValueError, match="Parquet"):
        parquet.read(LEDGER)
    with pytest.raises(ValueError, match="Parquet"):
        list(parquet.batches(LEDGER, batch_size=2))
    indexed.to_parquet(parquet.path, index=False)
    pd.testing.assert_frame_equal(parquet.read(LEDGER), source)


@pytest.mark.parametrize("source", ["parquet", "sql"])
def test_schema_before_empty_stream(tmp_path: Path, source: str) -> None:
    sql = DuckDBSource(tmp_path / "ledger.db", "ledger")
    parquet = FileSource(tmp_path / "ledger.parquet")
    with connect_duckdb(sql.database) as db:
        db.execute("CREATE TABLE ledger(unexpected BIGINT)")
        db.execute("COPY ledger TO ? (FORMAT PARQUET)", [str(parquet.path)])
    adapter = sql if source == "sql" else parquet
    with pytest.raises(ValueError, match="batch read failed"):
        list(adapter.batches(LEDGER, batch_size=2))
