"""Reconcile independent controls across two physical representations."""

from collections.abc import Generator
from decimal import localcontext
from pathlib import Path
from traceback import format_exception

import pandas as pd
import pytest
from ml_adapters import DuckDBSource, FileSource
from ml_adapters.duckdb_store import connect_duckdb
from ml_contracts import ColumnSpec, DatasetSpec, SplitSpec
from ml_contracts.intake import ControlTotal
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
    for adapter in (csv, DuckDBSource(database, "orders")):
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
