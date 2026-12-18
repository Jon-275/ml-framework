"""The Zenodo B2B FMCG source: reading the workbook, and what is known at a cut-off month."""

from __future__ import annotations

import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pytest
from ml_adapters.snapshots import sha256_file
from ml_delivery import fmcg
from ml_delivery.fmcg import (
    AHEAD,
    FEATURES,
    HISTORY,
    MONTHS,
    Panel,
    block_of,
    fmcg_frame,
    read_fmcg,
    tenure_band,
)
from ml_delivery.public_fetch import SOURCES, SourceDigestError, require_https

NS = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
#: Pinned so a change of the hash or its buckets, which would move customers, fails here.
EXPECTED_BLOCKS = {"0000000003": "train", "0000000006": "train", "0000000011": "calibrate"}
LEAKY = ("frequently buy", "count blank", "monetary", "Average")
HEADER = [
    "Customer ID",
    "Customer_Group",
    "payment_term",
    *(f"{kind}_{month}" for month in MONTHS for kind in ("trx_count", "spend", "active")),
    *LEAKY,
]


def _letters(column: int) -> str:
    """The spreadsheet letters of a zero-based column."""
    text = ""
    column += 1
    while column:
        column, rest = divmod(column - 1, 26)
        text = chr(65 + rest) + text
    return text


def _workbook(path: Path, rows: list[dict[str, object]], header: list[str] | None = None) -> Path:
    """A made-up workbook.

    A ``str`` cell goes through the shared strings, a number is written as it
    is, ``("formula", text)`` is a formula with cached text (as the real file
    repeats an id), and ``("raw", xml)`` is the cell's inner XML with its
    attributes, for cells a spreadsheet should never hold here.
    """
    names = HEADER if header is None else header
    strings: list[str] = []
    lines = []
    table: list[dict[str, object]] = [dict(zip(names, names, strict=False)), *rows]
    for number, cells in enumerate(table, start=1):
        parts = []
        for column, name in enumerate(names):
            value = cells.get(name)
            if value is None or (number == 1 and names.index(name) != column):
                value = name if number == 1 else None
            if value is None:
                continue
            reference = f'r="{_letters(column)}{number}"'
            if isinstance(value, str):
                strings.append(value)
                parts.append(f'<c {reference} t="s"><v>{len(strings) - 1}</v></c>')
            elif isinstance(value, tuple) and value[0] == "formula":
                parts.append(f'<c {reference} t="str"><f>A1</f><v>{value[1]}</v></c>')
            elif isinstance(value, tuple):
                parts.append(f"<c {reference} {value[1]}</c>")
            else:
                parts.append(f"<c {reference}><v>{value}</v></c>")
        lines.append(f'<row r="{number}">{"".join(parts)}</row>')
    shared = "".join(f"<si><t>{escape(text)}</t></si>" for text in strings)
    with zipfile.ZipFile(path, "w") as book:
        book.writestr("xl/sharedStrings.xml", f"<sst {NS}>{shared}</sst>")
        book.writestr(
            "xl/worksheets/sheet1.xml",
            f"<worksheet {NS}><sheetData>{''.join(lines)}</sheetData></worksheet>",
        )
    return path


def _read(path: Path, rows: int | None = None, customers: int | None = None) -> Panel:
    """Read a made-up workbook: no pinned digest, and only the counts a test names."""
    return read_fmcg(path, sha256=None, rows=rows, customers=customers)


def _row(customer: object, group: str = "14", **months: tuple[object, object]) -> dict[str, object]:
    """One sheet row: ``m202401=(orders, spend)`` fills a month; the leaky columns are filled."""
    cells: dict[str, object] = {"Customer ID": customer, "Customer_Group": group}
    cells["payment_term"] = ("raw", 't="e"><v>#N/A</v>')  # the real sheet's failed lookup
    for name, (orders, spend) in months.items():
        month = name[1:]
        cells[f"trx_count_{month}"] = orders
        cells[f"spend_{month}"] = spend
        cells[f"active_{month}"] = 1
    for name in LEAKY:
        cells[name] = 999
    return cells


def _panel(orders: dict[str, dict[str, int]]) -> Panel:
    """A panel from ``{customer: {month: orders}}``; each order is worth 100."""
    customers = tuple(orders)
    counts = np.zeros((len(customers), len(MONTHS)), dtype=np.int64)
    for row, customer in enumerate(customers):
        for month, count in orders[customer].items():
            counts[row, MONTHS.index(month)] = count
    return Panel(customers, counts, counts * 100.0, len(customers))


def test_the_workbook_is_read_as_one_row_per_customer(tmp_path: Path) -> None:
    """A customer in two groups is one row with its orders and spend summed; blanks are zero.

    Its second row repeats the id with a formula's cached text, as 50,906 rows of the real
    file do; reading that cell as a shared-string index would give another customer.
    """
    rows = [
        _row("0000000003", "47", m202301=(4, 1000.5), m202501=(1, 10.0)),
        _row(("formula", "0000000003"), "69", m202301=(1, 99.5)),
        _row("0000000006", "14", m202302=(2, 300.0)),
    ]
    panel = _read(_workbook(tmp_path / "book.xlsx", rows), rows=3, customers=2)
    assert panel.customers == ("0000000003", "0000000006") and panel.source_rows == 3
    assert panel.orders.shape == (2, 25) and panel.orders.dtype == np.int64
    assert panel.orders[0, 0] == 5 and panel.spend[0, 0] == 1100.0
    assert panel.orders[0, 24] == 1 and panel.orders[1].tolist() == [0, 2, *([0] * 23)]
    assert panel.orders.sum() == 8 and panel.spend.sum() == 1410.0


def test_the_months_and_the_pinned_counts_are_the_real_files() -> None:
    """Twenty-five months in order; the registered source, its rows and customers are pinned."""
    assert len(MONTHS) == 25 and MONTHS[0] == "202301" and MONTHS[-1] == "202501"
    assert list(MONTHS) == sorted(MONTHS)
    source = SOURCES["fmcg"]
    assert require_https(source.url) == source.url and "zenodo.org/records/17802079" in source.url
    assert source.sha256 == fmcg.FMCG_SHA256 and len(source.sha256) == 64
    assert 151_702_257 <= source.max_bytes < 200_000_000
    assert (fmcg.FMCG_ROWS, fmcg.FMCG_CUSTOMERS) == (299_491, 248_585)


GOOD = "0000000001"


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        ([_row("#N/A", m202301=(1, 1.0))], "no ten-digit customer id"),
        ([{"Customer_Group": "14"}], "no ten-digit customer id"),
        ([_row(3, m202301=(1, 1.0))], "no ten-digit customer id"),
        ([_row(" 0000000003", m202301=(1, 1.0))], "no ten-digit customer id"),
        ([_row("3", m202301=(1, 1.0))], "no ten-digit customer id"),
        ([_row(GOOD, m202301=(-1, 1.0))], "month 202301 is not a number"),
        ([_row(GOOD, m202301=(1, -1.0))], "month 202301 is not a number"),
        ([_row(GOOD, m202301=(1.5, 1.0))], "not a count or amount"),
        ([_row(GOOD, m202301=(1, "lots"))], "month 202301 is not a number"),
        ([_row(GOOD, m202301=(1, ("raw", "><v>inf</v>")))], "month 202301 is not a number"),
        ([_row(GOOD, m202301=(("raw", "><v>1_0</v>"), 1.0))], "month 202301 is not a number"),
        ([_row(GOOD, m202301=(("raw", 't="b"><v>1</v>'), 1.0))], "month 202301 is not a number"),
        ([_row(GOOD, m202301=(("raw", "><f>B2*2</f>"), 1.0))], "month 202301 is not a number"),
        (
            [_row(GOOD, m202301=(("raw", 't="inlineStr"><is><t>4</t></is>'), 1.0))],
            "month 202301 is not a number",
        ),
        ([_row(("raw", 't="s"><v>99</v>'), m202301=(1, 1.0))], "outside the workbook's strings"),
        ([_row(("raw", 't="s"><v>-1</v>'), m202301=(1, 1.0))], "outside the workbook's strings"),
    ],
)
def test_a_cell_that_is_not_what_its_column_holds_is_refused(
    tmp_path: Path, rows: list[dict[str, object]], match: str
) -> None:
    """Nothing is read as zero, or as a number it does not show: the read stops instead."""
    with pytest.raises(SourceDigestError, match=match):
        _read(_workbook(tmp_path / "book.xlsx", rows))


def test_the_pinned_digest_and_counts_are_checked(tmp_path: Path) -> None:
    """Other bytes, one row more or fewer, or another number of customers stop the read."""
    rows = [_row(GOOD, m202301=(1, 1.0)), _row("0000000002", m202301=(1, 1.0))]
    book = _workbook(tmp_path / "book.xlsx", rows)
    assert _read(book, rows=2, customers=2).source_rows == 2
    for wrong in (1, 3):
        with pytest.raises(SourceDigestError, match=f"has 2 rows, not {wrong}"):
            _read(book, rows=wrong)
    with pytest.raises(SourceDigestError, match="has 2 customers, not 1"):
        _read(book, rows=2, customers=1)
    with pytest.raises(SourceDigestError, match="SHA-256 is not the pinned one"):
        read_fmcg(book)
    assert read_fmcg(book, sha256=sha256_file(book), rows=2, customers=2).customers == (
        GOOD,
        "0000000002",
    )


def test_a_file_that_is_not_the_workbook_is_refused_with_one_kind_of_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every way a file can be wrong ends as the same error, never a stray one."""
    plain = tmp_path / "plain.xlsx"
    plain.write_bytes(b"not a zip")
    with pytest.raises(SourceDigestError, match="not the expected workbook"):
        _read(plain)
    with zipfile.ZipFile(tmp_path / "other.xlsx", "w") as book:
        book.writestr("xl/sharedStrings.xml", f"<sst {NS}></sst>")
    with pytest.raises(SourceDigestError, match="not the expected workbook"):
        _read(tmp_path / "other.xlsx")
    for name, sheet in (
        ("broken", f"<worksheet {NS}><sheetData><row>"),
        ("entity", f'<!DOCTYPE x [<!ENTITY a "b">]><worksheet {NS}>&a;</worksheet>'),
    ):
        with zipfile.ZipFile(tmp_path / f"{name}.xlsx", "w") as book:
            book.writestr("xl/sharedStrings.xml", f"<sst {NS}></sst>")
            book.writestr("xl/worksheets/sheet1.xml", sheet)
        with pytest.raises(SourceDigestError, match="not the expected workbook"):
            _read(tmp_path / f"{name}.xlsx")
    short = [name for name in HEADER if name != "spend_202407"]
    with pytest.raises(SourceDigestError, match="0 columns called spend_202407"):
        _read(_workbook(tmp_path / "short.xlsx", [], short))
    with pytest.raises(SourceDigestError, match="2 columns called spend_202407"):
        _read(_workbook(tmp_path / "twice.xlsx", [], [*HEADER, "spend_202407"]))
    with zipfile.ZipFile(tmp_path / "ref.xlsx", "w") as book:
        book.writestr("xl/sharedStrings.xml", f"<sst {NS}></sst>")
        sheet = f"<worksheet {NS}><sheetData><row><c><v>1</v></c></row></sheetData></worksheet>"
        book.writestr("xl/worksheets/sheet1.xml", sheet)
    with pytest.raises(SourceDigestError, match="no usable reference"):
        _read(tmp_path / "ref.xlsx")
    with zipfile.ZipFile(tmp_path / "empty.xlsx", "w") as book:
        book.writestr("xl/sharedStrings.xml", f"<sst {NS}></sst>")
        book.writestr("xl/worksheets/sheet1.xml", f"<worksheet {NS}></worksheet>")
    with pytest.raises(SourceDigestError, match="empty"):
        _read(tmp_path / "empty.xlsx")
    good = _workbook(tmp_path / "good.xlsx", [_row(GOOD, m202301=(1, 1.0))])
    monkeypatch.setattr(fmcg, "_MAX_SHEET_BYTES", 100)
    with pytest.raises(SourceDigestError, match="first sheet is larger"):
        _read(good)
    monkeypatch.setattr(fmcg, "_MAX_SHEET_BYTES", 10**9)
    monkeypatch.setattr(fmcg, "_MAX_STRINGS_BYTES", 100)
    with pytest.raises(SourceDigestError, match="string table is larger"):
        _read(good)


def test_only_customers_who_ordered_in_the_last_three_months_are_at_risk() -> None:
    """Eligibility reads the three months ending at the cut-off; the label the three after."""
    panel = _panel(
        {
            "d-stayed": {"202410": 1, "202412": 1},
            "c-stopped": {"202408": 2},
            "b-left-earlier": {"202407": 5, "202411": 9},
            "a-quiet-since": {"202409": 1},
        }
    )
    spec, frame = fmcg_frame(panel, "202410")
    assert frame.customer.tolist() == ["a-quiet-since", "c-stopped", "d-stayed"]
    assert frame.stopped.tolist() == [1, 1, 0]
    assert frame.months_since_last_order.tolist() == [1.0, 2.0, 0.0]
    assert spec.target == "stopped" and spec.features == FEATURES
    assert spec.entity_columns == ("customer",) and "tenure_band" not in spec.features
    kinds = {column.name: column.availability for column in spec.columns}
    assert kinds["stopped"] == "after_outcome" and kinds["log_orders_3"] == "at_origin"


def test_the_label_reads_exactly_the_three_months_after_the_cut_off() -> None:
    """An order in the third month after counts; one in the fourth, or in the cut-off month, not."""
    panel = _panel(
        {
            "a-third-month": {"202406": 1, "202410": 1},
            "b-fourth-month": {"202406": 1, "202411": 1},
            "c-cut-off-month-only": {"202407": 3},
            "d-first-month": {"202405": 1, "202408": 1},
        }
    )
    _, frame = fmcg_frame(panel, "202407")
    assert dict(zip(frame.customer, frame.stopped, strict=True)) == {
        "a-third-month": 0,
        "b-fourth-month": 1,
        "c-cut-off-month-only": 1,
        "d-first-month": 0,
    }
    with pytest.raises(ValueError, match="no customer ordered"):
        fmcg_frame(_panel({"gone": {"202401": 1}}), "202407")
    assert set(frame.columns) == {"customer", *FEATURES, "tenure_band", "block", "stopped"}


def test_features_are_what_the_twelve_months_to_the_cut_off_show() -> None:
    """Each feature of one hand-made customer, worked out by hand."""
    orders = {"202405": 2, "202407": 5, "202408": 1, "202409": 3, "202410": 4, "202411": 7}
    panel = _panel({"a": orders})
    _, frame = fmcg_frame(panel, "202410")
    row = frame.iloc[0]
    assert row.months_since_last_order == 0 and row.tenure_months == 6
    assert (row.active_months_3, row.active_months_6, row.active_months_12) == (3, 5, 5)
    assert row.log_orders_3 == pytest.approx(np.log1p(8))
    assert row.log_orders_12 == pytest.approx(np.log1p(15))
    assert row.log_spend_3 == pytest.approx(np.log1p(800.0))
    assert row.log_spend_12 == pytest.approx(np.log1p(1500.0))
    assert row.log_spend_per_order_12 == pytest.approx(np.log1p(100.0))
    assert row.order_trend_3 == 8 - 7 and row.order_rate == pytest.approx(5 / 6)
    assert row.tenure_band == "4 to 11 months" and row.stopped == 0
    assert [tenure_band(m) for m in (1, 3, 4, 11, 12)] == [
        "1 to 3 months",
        "1 to 3 months",
        "4 to 11 months",
        "4 to 11 months",
        "12 months or more",
    ]


def test_nothing_after_the_cut_off_or_before_the_window_reaches_a_feature() -> None:
    """Changing later months changes only the label; changing older months changes nothing."""
    rng = np.random.default_rng(7)
    orders = rng.integers(0, 4, size=(200, len(MONTHS)))
    customers = tuple(f"c{row:03d}" for row in range(200))
    base = Panel(customers, orders, orders * 50.0, 200)
    at = MONTHS.index("202407")
    later = orders.copy()
    later[:, at + 1 :] = rng.integers(0, 2, size=later[:, at + 1 :].shape)
    older = orders.copy()
    older[:, : at + 1 - HISTORY] = 9
    _, first = fmcg_frame(base, "202407")
    _, changed_after = fmcg_frame(Panel(customers, later, later * 50.0, 200), "202407")
    _, changed_before = fmcg_frame(Panel(customers, older, older * 50.0, 200), "202407")
    shown = ["customer", *FEATURES, "tenure_band", "block"]
    assert first[shown].equals(changed_after[shown])
    assert not first.stopped.equals(changed_after.stopped)
    assert first.equals(changed_before)


def test_a_customer_is_always_in_the_same_block() -> None:
    """The block comes from the customer id alone: the same at every cut-off, about 60/20/20."""
    known = {name: block_of(name) for name in ("0000000003", "0000000006", "0000000011")}
    assert known == EXPECTED_BLOCKS
    blocks = [block_of(f"{number:010d}") for number in range(20_000)]
    shares = {name: blocks.count(name) / len(blocks) for name in ("train", "calibrate", "report")}
    assert shares["train"] == pytest.approx(0.6, abs=0.02)
    assert shares["calibrate"] == pytest.approx(0.2, abs=0.02)
    panel = _panel({f"{n:010d}": {"202401": 1, "202404": 1, "202407": 1} for n in range(300)})
    seen: dict[str, set[str]] = {}
    for cutoff in ("202401", "202404", "202407"):
        _, frame = fmcg_frame(panel, cutoff)
        for customer, block in zip(frame.customer, frame.block, strict=True):
            seen.setdefault(customer, set()).add(block)
    assert len(seen) == 300 and all(len(found) == 1 for found in seen.values())


@pytest.mark.parametrize("cutoff", ["202311", "202411", "202501", "202613", "2024-07"])
def test_a_cut_off_without_history_or_a_label_window_is_refused(cutoff: str) -> None:
    """A cut-off needs twelve months before it and three after it inside the panel."""
    with pytest.raises(ValueError, match="month of the panel|does not leave"):
        fmcg_frame(_panel({"a": {"202401": 1}}), cutoff)
    assert MONTHS[HISTORY - 1] == "202312" and MONTHS[-1 - AHEAD] == "202410"
