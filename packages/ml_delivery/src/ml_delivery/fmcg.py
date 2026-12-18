"""Zenodo "B2B FMCG data": the monthly ordering panel, and what is known at a cut-off month.

The source is one Excel workbook (Gozali, 2025, doi 10.5281/zenodo.17802079,
CC BY 4.0). Its first sheet has one row per customer and customer group, with
an order count and a spend amount for each month from January 2023 to
January 2025. The source names no company, country or currency, and has no
label: "stopped ordering" is this project's definition, not the source's.

:func:`read_fmcg` streams the workbook into one row per customer.
:func:`fmcg_frame` builds, for one cut-off month, the customers who ordered in
the three months ending there, what was known about each of them at the
cut-off, and whether they ordered in the three months after it.

Four columns of the sheet sum up the whole period (``frequently buy``,
``count blank``, ``monetary``, ``Average``) and would leak what happened after
any cut-off; they are never read, and nor are ``Customer_Group``,
``payment_term`` or the second sheet.
"""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Final

import numpy as np
import pandas as pd
from defusedxml import DefusedXmlException
from defusedxml.ElementTree import ParseError, iterparse
from ml_adapters.snapshots import sha256_file
from ml_contracts import DatasetSpec

from .public_fetch import SOURCES, SourceDigestError

FMCG_URL: Final = SOURCES["fmcg"].url
FMCG_SHA256: Final = SOURCES["fmcg"].sha256
#: Rows of the sheet (one per customer and customer group) and the customers behind them.
FMCG_ROWS: Final = 299_491
FMCG_CUSTOMERS: Final = 248_585
#: The months of the panel, in order: January 2023 to January 2025.
MONTHS: Final[tuple[str, ...]] = tuple(
    f"{year}{month:02d}" for year in (2023, 2024, 2025) for month in range(1, 13)
)[:25]
#: Months of history a feature may read, and months a label looks ahead.
HISTORY: Final = 12
RECENT: Final = 3
AHEAD: Final = 3
#: The features, in order. All are numbers known at the cut-off.
FEATURES: Final[tuple[str, ...]] = (
    "months_since_last_order",
    "active_months_3",
    "active_months_6",
    "active_months_12",
    "log_orders_3",
    "log_orders_12",
    "log_spend_3",
    "log_spend_12",
    "log_spend_per_order_12",
    "order_trend_3",
    "tenure_months",
    "order_rate",
)
TENURE_BANDS: Final[tuple[str, ...]] = ("1 to 3 months", "4 to 11 months", "12 months or more")

_NS: Final = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_STRINGS: Final = "xl/sharedStrings.xml"
_SHEET: Final = "xl/worksheets/sheet1.xml"
#: Bounds on what is read from the workbook, whatever its zip directory declares: a little
#: above the pinned file's 29 MB string table and 784 MB first sheet.
_MAX_STRINGS_BYTES: Final = 35_000_000
_MAX_SHEET_BYTES: Final = 850_000_000
_ID: Final = "Customer ID"
_CUSTOMER: Final = re.compile(r"[0-9]{10}")
_NUMBER: Final = re.compile(r"[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?")
_REFERENCE: Final = re.compile(r"([A-Z]{1,3})[0-9]+")
#: What a bad workbook can raise while it is read; each becomes a :class:`SourceDigestError`.
_BAD_FILE: Final = (
    zipfile.BadZipFile,
    KeyError,
    ParseError,
    DefusedXmlException,
    zlib.error,
    EOFError,
    OSError,
)


@dataclass(frozen=True)
class Panel:
    """One row per customer: orders and spend in each month of :data:`MONTHS`."""

    customers: tuple[str, ...]
    orders: np.ndarray
    spend: np.ndarray
    #: Rows of the sheet behind the customers: a customer in several groups has several.
    source_rows: int


class _Bounded:
    """A file that refuses to give more than ``limit`` bytes."""

    def __init__(self, stream: IO[bytes], limit: int, what: str) -> None:
        """Wrap ``stream``; ``what`` names it in the error."""
        self._stream, self._left, self._what = stream, limit, what

    def read(self, size: int = -1) -> bytes:
        """Read up to ``size`` bytes, or fail once the limit is passed."""
        data = self._stream.read(65_536 if size < 0 else size)
        self._left -= len(data)
        if self._left < 0:
            raise SourceDigestError(f"the workbook's {self._what} is larger than expected")
        return data


def _column(reference: str | None) -> int:
    """The zero-based column of a cell reference such as ``AB12``.

    Raises:
        SourceDigestError: the cell has no reference, or one that is not letters then digits.
    """
    found = _REFERENCE.fullmatch(reference or "")
    if found is None:
        raise SourceDigestError("a cell of the workbook has no usable reference")
    index = 0
    for letter in found.group(1):
        index = index * 26 + ord(letter) - 64
    return index - 1


def _shared_strings(book: zipfile.ZipFile) -> list[str]:
    """The workbook's shared strings, in order (phonetic runs left out)."""
    strings: list[str] = []
    with book.open(_STRINGS) as stream:
        for _, element in iterparse(_Bounded(stream, _MAX_STRINGS_BYTES, "string table")):
            if element.tag == _NS + "si":
                runs = [*element.findall(_NS + "t"), *element.findall(f"{_NS}r/{_NS}t")]
                strings.append("".join(text.text or "" for text in runs))
                element.clear()
    return strings


def _rows(book: zipfile.ZipFile, strings: list[str]) -> Iterator[dict[int, tuple[str, str]]]:
    """Each row of the first sheet, one at a time: its filled cells as ``(kind, text)``.

    ``kind`` is ``"text"`` for a shared string or a formula's cached text,
    ``"number"`` for a plain number and ``"other"`` for anything else (an
    error cell, a boolean, an inline string, a formula with no cached value).
    The reader refuses an ``"other"`` cell in a column it uses, so no such
    cell is ever read as zero or as a number it does not show.
    """
    with book.open(_SHEET) as stream:
        for _, element in iterparse(_Bounded(stream, _MAX_SHEET_BYTES, "first sheet")):
            if element.tag != _NS + "row":
                continue
            cells: dict[int, tuple[str, str]] = {}
            for cell in element.iter(_NS + "c"):
                value, kind = cell.find(_NS + "v"), cell.get("t", "n")
                column = _column(cell.get("r"))
                if value is None or value.text is None:
                    if cell.find(_NS + "f") is not None or cell.find(_NS + "is") is not None:
                        cells[column] = ("other", "")
                    continue
                if column in cells:
                    raise SourceDigestError("a row of the workbook has two cells in one column")
                if kind == "s":
                    if not value.text.isdecimal() or int(value.text) >= len(strings):
                        raise SourceDigestError("a cell points outside the workbook's strings")
                    cells[column] = ("text", strings[int(value.text)])
                elif kind in ("str", "n"):
                    cells[column] = ("text" if kind == "str" else "number", value.text)
                else:
                    cells[column] = ("other", value.text)
            element.clear()
            yield cells


def _month_cells(cells: dict[int, tuple[str, str]], columns: list[tuple[int, int]]) -> np.ndarray:
    """One row's order count and spend per month, as a ``(2, months)`` array."""
    found = np.zeros((2, len(columns)), dtype=np.float64)
    for position, pair in enumerate(columns):
        for kind, column in enumerate(pair):
            if column not in cells:
                continue
            cell_kind, text = cells[column]
            if cell_kind != "number" or _NUMBER.fullmatch(text) is None:
                raise SourceDigestError(f"a cell of month {MONTHS[position]} is not a number")
            found[kind, position] = float(text)
    counts = found[0]
    if not (np.isfinite(found).all() and (counts == counts.round()).all()):
        raise SourceDigestError("a row of the workbook holds a value that is not a count or amount")
    return found


def _header(cells: dict[int, tuple[str, str]]) -> tuple[int, list[tuple[int, int]]]:
    """The customer id's column and each month's (order count, spend) columns."""
    names = [text for _, text in cells.values()]
    wanted = [_ID, *(f"{kind}_{month}" for month in MONTHS for kind in ("trx_count", "spend"))]
    for name in wanted:
        if names.count(name) != 1:
            raise SourceDigestError(
                f"the workbook's first sheet has {names.count(name)} columns called {name}"
            )
    header = {text: column for column, (_, text) in cells.items()}
    months = [(header[f"trx_count_{month}"], header[f"spend_{month}"]) for month in MONTHS]
    return header[_ID], months


def read_fmcg(
    archive: Path,
    *,
    sha256: str | None = FMCG_SHA256,
    rows: int | None = FMCG_ROWS,
    customers: int | None = FMCG_CUSTOMERS,
) -> Panel:
    """The ordering panel from the workbook ``archive``, one row per customer.

    The sheet's rows are summed over customer group, in the order of the
    sheet; customers are in the order they first appear. The file's SHA-256,
    its number of rows and its number of customers must be the pinned ones;
    a test passes ``None`` (or its own counts) for a made-up workbook.

    Raises:
        SourceDigestError: the file is not the pinned one, is not a workbook
            with the expected sheet, header and counts, a customer id is not
            ten digits, a cell is not of the kind its column holds, or an
            order count or amount is not a whole or a plain number.
    """
    if sha256 is not None and sha256_file(archive) != sha256:
        raise SourceDigestError("the workbook's SHA-256 is not the pinned one")
    index: dict[str, int] = {}
    totals: list[np.ndarray] = []
    seen = -1
    try:
        with zipfile.ZipFile(archive) as book:
            columns: list[tuple[int, int]] = []
            identifier = 0
            for seen, cells in enumerate(_rows(book, _shared_strings(book))):
                if seen == 0:
                    identifier, columns = _header(cells)
                    continue
                kind, customer = cells.get(identifier, ("", ""))
                if kind != "text" or _CUSTOMER.fullmatch(customer) is None:
                    raise SourceDigestError("a row of the workbook has no ten-digit customer id")
                found = _month_cells(cells, columns)
                row = index.setdefault(customer, len(index))
                if row == len(totals):
                    totals.append(found)
                else:
                    totals[row] += found
    except _BAD_FILE as error:
        raise SourceDigestError(f"the file is not the expected workbook: {error}") from error
    if seen < 0:
        raise SourceDigestError("the workbook's first sheet is empty")
    if rows is not None and seen != rows:
        raise SourceDigestError(f"the workbook's first sheet has {seen} rows, not {rows}")
    if customers is not None and len(index) != customers:
        raise SourceDigestError(f"the workbook has {len(index)} customers, not {customers}")
    stacked = np.stack(totals) if totals else np.zeros((0, 2, len(MONTHS)))
    return Panel(tuple(index), stacked[:, 0, :].astype(np.int64), stacked[:, 1, :].copy(), seen)


def block_of(customer: str) -> str:
    """The block a customer is always in: 60% train, 20% calibrate, 20% report."""
    bucket = int(hashlib.sha256(customer.encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 60 else "calibrate" if bucket < 80 else "report"


def tenure_band(months: int) -> str:
    """The band of :data:`TENURE_BANDS` for a tenure of ``months``."""
    return TENURE_BANDS[0 if months <= 3 else 1 if months <= 11 else 2]


def fmcg_frame(panel: Panel, cutoff: str) -> tuple[DatasetSpec, pd.DataFrame]:
    """The customers at risk at ``cutoff``, what was known then, and what happened next.

    A customer is in the frame when it ordered in at least one of the
    :data:`RECENT` months ending at ``cutoff``. Every feature reads only the
    :data:`HISTORY` months ending at ``cutoff``; ``stopped`` is 1 when the
    customer placed no order in the :data:`AHEAD` months after it. Rows are in
    the order of the customer id.

    Raises:
        ValueError: ``cutoff`` is not a month of the panel, it leaves fewer
            than :data:`HISTORY` months before it or :data:`AHEAD` after it, or
            no customer is at risk at it.

    ``tenure_months`` counts from the customer's first order *inside the
    twelve months*, so a customer who ordered before them and again only
    lately has a short tenure: it is recent history, not the age of the account.
    """
    if cutoff not in MONTHS:
        raise ValueError(f"{cutoff} is not a month of the panel")
    at = MONTHS.index(cutoff)
    if at + 1 < HISTORY or at + AHEAD >= len(MONTHS):
        raise ValueError(f"{cutoff} does not leave {HISTORY} months before and {AHEAD} after")
    orders = panel.orders[:, at + 1 - HISTORY : at + 1]
    spend = panel.spend[:, at + 1 - HISTORY : at + 1]
    after = panel.orders[:, at + 1 : at + 1 + AHEAD]
    active = orders > 0
    eligible = active[:, -RECENT:].any(axis=1)
    if not eligible.any():
        raise ValueError(f"no customer ordered in the {RECENT} months ending at {cutoff}")
    order = np.array(sorted(np.flatnonzero(eligible), key=lambda row: panel.customers[row]))
    orders, spend, after, active = orders[order], spend[order], after[order], active[order]
    last = HISTORY - 1 - np.argmax(active[:, ::-1], axis=1)
    first = np.argmax(active, axis=1)
    tenure = HISTORY - first
    total_orders = orders.sum(axis=1)
    frame = pd.DataFrame(
        {
            "customer": [panel.customers[row] for row in order],
            "months_since_last_order": (HISTORY - 1 - last).astype(np.float64),
            "active_months_3": active[:, -3:].sum(axis=1).astype(np.float64),
            "active_months_6": active[:, -6:].sum(axis=1).astype(np.float64),
            "active_months_12": active.sum(axis=1).astype(np.float64),
            "log_orders_3": np.log1p(orders[:, -3:].sum(axis=1)),
            "log_orders_12": np.log1p(total_orders),
            "log_spend_3": np.log1p(spend[:, -3:].sum(axis=1)),
            "log_spend_12": np.log1p(spend.sum(axis=1)),
            "log_spend_per_order_12": np.log1p(spend.sum(axis=1) / np.maximum(total_orders, 1)),
            "order_trend_3": (orders[:, -3:].sum(axis=1) - orders[:, -6:-3].sum(axis=1)).astype(
                np.float64
            ),
            "tenure_months": tenure.astype(np.float64),
            "order_rate": active.sum(axis=1) / tenure,
        }
    )
    frame["tenure_band"] = [tenure_band(int(months)) for months in tenure]
    frame["block"] = [block_of(customer) for customer in frame.customer]
    frame["stopped"] = (after.sum(axis=1) == 0).astype(np.int64)
    return _spec(frame), frame


def _spec(frame: pd.DataFrame) -> DatasetSpec:
    """The dataset contract of a cut-off frame: customers are the entities of the split."""
    kinds = {name: "float" for name in FEATURES} | {"stopped": "integer"}
    columns = [
        {
            "name": name,
            "dtype": kinds.get(name, "string"),
            "availability": "after_outcome" if name == "stopped" else "at_origin",
        }
        for name in frame.columns
    ]
    return DatasetSpec.model_validate_json(
        json.dumps(
            {
                "dataset_id": "zenodo-b2b-fmcg",
                "columns": columns,
                "features": list(FEATURES),
                "target": "stopped",
                "primary_key": ["customer"],
                "entity_columns": ["customer"],
                "split": {"strategy": "entity", "seed": 42},
            }
        )
    )
