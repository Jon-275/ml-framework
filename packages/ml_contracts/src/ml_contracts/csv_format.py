"""Strict CSV reading, validation against a :class:`FeatureSchema`, and safe writing.

Every CSV the packages read or write goes through this module, which is built
on the standard library's :mod:`csv` parser, so quoted delimiters, doubled
quotes, embedded newlines and CRLF line endings are handled the same way
everywhere. It works on bytes and binary streams; callers open the files.

**Reading** (:func:`parse_csv`, :func:`iter_csv`):

* The encoding is declared (UTF-8 by default). A UTF-8 byte-order mark is
  removed; bytes that are not valid in the declared encoding, NUL bytes (a
  UTF-16 file declared as UTF-8) and a byte-order mark of another encoding
  are ``CSV_ENCODING`` errors naming the line.
* The first record is the header. Its names must be non-blank and unique, and
  match the declared columns when there are any.
* Every record must have as many fields as the header. A value holding an
  unquoted delimiter (``Acme, Inc.``) therefore fails with ``CSV_FIELD_COUNT``
  instead of shifting the columns after it; a short record is never padded.
* Completely blank lines are skipped (they hold no values) but still count
  towards row numbers.

**The whole file fails, with a report** (:class:`CSVValidationError`): a file
with any problem yields no rows at all. Every problem is listed with its row
(the record's row number as a spreadsheet shows it, the header being row 1),
the physical line where the record starts, the column number and name, and a
stable code. Rejecting rows one by one was not chosen because a scoring or
training run on the remaining rows silently leaves accounts out, and a
ragged row means the alignment of the file cannot be trusted. At most
:data:`MAX_ISSUES` problems are kept, followed by ``CSV_TOO_MANY_ISSUES``.

**Validation** (:func:`validate_csv`) types each cell by its feature's dtype
(see :func:`parse_cell`) and then runs :meth:`FeatureSchema.validate_rows`,
so a CSV is held to the same rules as a serving payload. An empty cell is a
missing value and follows the feature's missing policy.

**Writing** (:func:`format_csv`) quotes as RFC 4180 requires, ends records
with CRLF and writes values in the form the reader types back, so a written
file reads back to the same values. With ``spreadsheet_safe=True`` (for files
meant to be opened in Excel, Google Sheets or similar) a text value that a
spreadsheet would run as a formula (one starting with ``=``, ``+``, ``-``,
``@``, a tab or a carriage return) is prefixed with ``'``; see
:func:`escape_spreadsheet_value`. Files read by programs are written verbatim.
"""

from __future__ import annotations

import codecs
import csv
import io
import math
import re
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Final, Protocol

from .base import SafeValueError
from .errors import GENERIC_MESSAGE, ErrorEnvelope
from .features import FeatureSchema, FeatureSpec, FeatureValidationError, ValidatedFrame

__all__ = [
    "ByteReader",
    "CSVIssue",
    "CSVTable",
    "CSVValidationError",
    "MAX_FIELD_LENGTH",
    "MAX_ISSUES",
    "encode_csv",
    "escape_spreadsheet_value",
    "format_csv",
    "iter_csv",
    "parse_cell",
    "parse_csv",
    "unescape_spreadsheet_value",
    "validate_csv",
]


class ByteReader(Protocol):
    """A binary stream as :func:`iter_csv` reads it: only ``read(size)`` is used.

    Any ``IO[bytes]`` (an open file, ``io.BytesIO``) is one, and so is a raw
    stream whose ``read`` always returns bytes.
    """

    def read(self, size: int = -1, /) -> bytes:
        """Up to ``size`` bytes (all that is left when ``size`` is -1); ``b""`` at the end."""
        ...


#: Problems kept per file; the rest are summarised by one ``CSV_TOO_MANY_ISSUES``.
MAX_ISSUES: Final = 1000
#: The longest value, in characters, that is read or written (``CSV_FIELD_TOO_LONG``).
MAX_FIELD_LENGTH: Final = 1_048_576
#: A whole number in decimal or exponent form (``1.2e3``) must be below 10**19 (int64 range).
_MAX_INTEGER_DIGITS: Final = 19

#: The first characters that make a spreadsheet treat a cell as a formula (OWASP).
_FORMULA_STARTS: Final = frozenset("=+-@\t\r")
# ASCII digits only: ``\d`` (and ``float()``) also take Arabic-Indic or full-width
# digits, which a CSV meant for these readers never holds on purpose.
_FLOAT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_INTEGER = re.compile(r"[+-]?[0-9]+")
_BOOLEANS: Final = {"true": True, "false": False}
_UTF8_BOM: Final = codecs.BOM_UTF8
# Bytes read before checking for a byte-order mark: the longest (UTF-32) is 4.
_BOM_PROBE: Final = 4
_UTF16_BOMS: Final = (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)
_UTF32_BOMS: Final = (codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)


@dataclass(frozen=True)
class CSVIssue:
    """One problem in a CSV file.

    ``row`` is the record's row number as a spreadsheet shows it (the header
    is row 1; 0 for a problem with the file as a whole), ``line`` the physical
    line where the record starts (they differ after a quoted value holding a
    newline), ``column`` the 1-based column number and ``field`` its name.
    ``code`` is stable and meant for programs. ``safe`` says whether
    ``message`` never quotes a value from the file.
    """

    row: int
    line: int
    column: int | None
    field: str | None
    code: str
    message: str
    safe: bool = True

    def __str__(self) -> str:
        """``row R (line L), column C (name): message``, omitting unknown parts."""
        where = f"row {self.row}" if self.row else "file"
        if self.line and self.line != self.row:
            where += f" (line {self.line})"
        if self.column is not None:
            where += f", column {self.column}"
            if self.field is not None:
                where += f" ({self.field})"
        elif self.field is not None:
            where += f", column {self.field!r}"
        return f"{where}: {self.message} [{self.code}]"


class CSVValidationError(ValueError):
    """An invalid file. The omitted count tracks problems beyond the detail limit."""

    def __init__(self, source: str, issues: Sequence[CSVIssue], *, omitted: int = 0) -> None:
        """Keep ``issues`` and build a message showing the first ten."""
        self.source = source
        self.issues = tuple(issues)
        self.omitted = omitted
        shown = "; ".join(str(issue) for issue in self.issues[:10])
        # The truncation marker describes other errors. It is not another problem.
        count = sum(i.code != "CSV_TOO_MANY_ISSUES" for i in self.issues) + omitted
        more = f" (and {count - 10} more)" if count > 10 else ""
        super().__init__(f"{source}: {count} problem(s): {shown}{more}")

    @property
    def codes(self) -> tuple[str, ...]:
        """The distinct issue codes, in first-seen order."""
        return tuple(dict.fromkeys(issue.code for issue in self.issues))

    def envelopes(self, request_id: str | None = None) -> tuple[ErrorEnvelope, ...]:
        """One :class:`ErrorEnvelope` per issue, ``field`` as ``rows[R].name``.

        A message that may quote the file becomes ``"invalid value"``; the
        code, row and column name are kept.
        """
        result = []
        for issue in self.issues:
            name = issue.field if issue.field is not None else "*"
            result.append(
                ErrorEnvelope(
                    code=issue.code,
                    message=(issue.message if issue.safe else GENERIC_MESSAGE)[:2048],
                    field=(f"rows[{issue.row}].{name}" if issue.row else name)[:256],
                    request_id=request_id,
                )
            )
        return tuple(result)


@dataclass(frozen=True)
class CSVTable:
    """A CSV file that passed the structural checks: its header and text rows.

    ``row_numbers`` and ``line_numbers`` give, for each row, its spreadsheet
    row number and the physical line where it starts, for error reports.
    """

    source: str
    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    row_numbers: tuple[int, ...]
    line_numbers: tuple[int, ...]

    def __len__(self) -> int:
        """The number of data rows."""
        return len(self.rows)

    def records(self) -> list[dict[str, str]]:
        """Each row as ``{column: text}``, in file order."""
        return [dict(zip(self.header, row, strict=True)) for row in self.rows]

    def column_number(self, name: str) -> int | None:
        """The 1-based position of column ``name``, or ``None`` if absent."""
        try:
            return self.header.index(name) + 1
        except ValueError:
            return None


class _Collector:
    """Issues of one file, bounded by :data:`MAX_ISSUES`."""

    def __init__(self) -> None:
        """Start with no issues."""
        self.issues: list[CSVIssue] = []
        self.dropped = 0

    def add(self, issue: CSVIssue) -> None:
        """Keep ``issue`` unless the bound is reached, then count it."""
        if len(self.issues) < MAX_ISSUES:
            self.issues.append(issue)
        else:
            self.dropped += 1

    def raise_if_any(self, source: str) -> None:
        """Raise :class:`CSVValidationError` if any issue was found."""
        if not self.issues:
            return
        issues = list(self.issues)
        if self.dropped:
            issues.append(
                CSVIssue(
                    0,
                    0,
                    None,
                    None,
                    "CSV_TOO_MANY_ISSUES",
                    f"{self.dropped} more problem(s) not listed",
                )
            )
        raise CSVValidationError(source, issues, omitted=self.dropped)


#: Bytes decoded at a time; a decode error is still located exactly (see _lines).
_CHUNK: Final = 64 * 1024
_LINE_END = re.compile(r"\r\n|\r|\n")
#: Characters the delimiter cannot be: they would not read back as a delimiter.
_BAD_DELIMITERS: Final = frozenset('"\r\n\x00')


class _Stop(Exception):
    """A problem that ends the reading of a file: bad bytes, quoting or length."""

    def __init__(self, issue: CSVIssue) -> None:
        """Keep the issue."""
        super().__init__(issue.message)
        self.issue = issue


class _FieldTooLong(Exception):
    """A value on physical ``line`` longer than :data:`MAX_FIELD_LENGTH`."""

    def __init__(self, line: int) -> None:
        """Keep the line."""
        super().__init__(f"line {line}")
        self.line = line


class _DecodeFailure(Exception):
    """Bytes on physical ``line`` that are not text in the declared encoding."""

    def __init__(self, line: int, message: str) -> None:
        """Keep the line and the safe message."""
        super().__init__(message)
        self.line = line
        self.message = message


def _check_delimiter(delimiter: str) -> None:
    """Raise ``ValueError`` for a delimiter that cannot be written and read back."""
    if len(delimiter) != 1 or delimiter in _BAD_DELIMITERS:
        raise ValueError(
            f"the delimiter must be one character other than a quote, CR, LF or NUL; "
            f"got {delimiter!r}"
        )


def _codec_name(encoding: str, source: str) -> str:
    """The canonical codec name of ``encoding``.

    Raises:
        CSVValidationError: the encoding is unknown.
    """
    try:
        return codecs.lookup(encoding).name
    except LookupError:
        raise CSVValidationError(
            source,
            [
                CSVIssue(
                    0,
                    0,
                    None,
                    None,
                    "CSV_ENCODING",
                    f"unknown encoding {encoding!r}; declare one such as 'utf-8' or 'cp1252'",
                )
            ],
        ) from None


def _foreign_bom(start: bytes, name: str, encoding: str) -> str | None:
    """Why ``start`` (the first bytes) cannot be text in codec ``name``, if it can't."""
    if name.startswith(("utf-16", "utf-32")):
        return None
    if start.startswith(_UTF32_BOMS):
        return f"the file starts with a UTF-32 byte-order mark; declared {encoding!r}"
    if start.startswith(_UTF16_BOMS):
        return (
            f"the file starts with a UTF-16 byte-order mark but the declared encoding is "
            f"{encoding!r}; declare encoding='utf-16'"
        )
    if start.startswith(_UTF8_BOM) and name not in ("utf-8", "utf-8-sig"):
        return (
            f"the file starts with a UTF-8 byte-order mark but the declared encoding is "
            f"{encoding!r}; declare encoding='utf-8'"
        )
    return None


def _lines(raw: ByteReader, name: str, encoding: str, delimiter: str) -> Iterator[str]:
    """The physical lines of ``raw``, decoded, each with its line ending.

    Lines end at CRLF, CR or LF, as in a text stream opened with
    ``newline=""``; endings are kept for the :mod:`csv` parser. Decoding is
    incremental, but a line is yielded only once it decoded completely, and
    a decode error is raised only when the line holding the bad bytes is
    requested. The :mod:`csv` parser asks for one line at a time, so the
    record being parsed when this raises is the record holding the bad bytes.

    Raises:
        _DecodeFailure: a foreign byte-order mark, bytes invalid in the
            encoding, or a NUL character, with the exact physical line.
        _FieldTooLong: a value longer than :data:`MAX_FIELD_LENGTH`, found
            while it is read rather than after it is buffered.
    """
    utf8 = name in ("utf-8", "utf-8-sig")
    # A UTF-8 BOM is stripped here, not by the utf-8-sig codec: that codec
    # drops it internally, so its error offsets would miss the BOM's 3 bytes.
    codec = "utf-8" if utf8 else name
    decoder = codecs.getincrementaldecoder(codec)(errors="strict")
    chunk = raw.read(_CHUNK)
    while 0 < len(chunk) < _BOM_PROBE:
        # A short first read may split a byte-order mark (UTF-32's is four
        # bytes), so read until the longest one fits, or the stream ends.
        more = raw.read(_CHUNK)
        if not more:
            break
        chunk += more
    reason = _foreign_bom(chunk, name, encoding)
    if reason is not None:
        raise _DecodeFailure(1, reason)
    fed = 0  # bytes passed to the decoder before ``chunk``
    if utf8 and chunk.startswith(_UTF8_BOM):
        chunk = chunk[len(_UTF8_BOM) :]
        fed = len(_UTF8_BOM)
        if not chunk:
            # The read held only the BOM: an empty chunk would end the stream.
            chunk = raw.read(_CHUNK)
    line = 1  # the physical line ``pending`` belongs to
    # The unfinished line, in pieces: each chunk's text is searched once, and
    # pieces are joined only when the line ends, so work stays linear.
    pending: list[str] = []
    run = 0  # characters, quotes aside, since the last delimiter on this line
    held_cr = False  # a CR ending the last chunk may be the first half of CRLF
    while True:
        final = not chunk
        state = decoder.getstate()
        failure: str | None = None
        try:
            text = decoder.decode(chunk, final)
        except UnicodeDecodeError as exc:
            # exc.start indexes the decoder's held-back bytes plus ``chunk``.
            held = state[0]
            offset = fed - len(held) + exc.start
            valid = codecs.getincrementaldecoder(codec)(errors="strict")
            valid.setstate(state)
            text = valid.decode(chunk[: max(exc.start - len(held), 0)], False)
            failure = (
                f"bytes at offset {offset} are not valid {encoding}; declare the file's "
                "encoding (for example encoding='cp1252' for an older Excel export)"
            )
        except UnicodeError as exc:  # a codec's own check, e.g. UTF-16 without a BOM
            text = ""
            failure = (
                f"bytes at offset {fed} cannot be read as {encoding} ({exc}); declare the "
                "file's encoding (for example encoding='utf-16-le')"
            )
        if held_cr:
            text, held_cr = "\r" + text, False
        if text.endswith("\r") and not final and failure is None:
            text, held_cr = text[:-1], True
        position = 0
        for match in _LINE_END.finditer(text):
            piece = text[position : match.end()]
            whole = "".join(pending) + piece if pending else piece
            pending, run = [], 0
            if "\x00" in whole:
                raise _DecodeFailure(line, _nul_message(encoding))
            yield whole
            line += 1
            position = match.end()
        tail = text[position:]
        if tail:
            pending.append(tail)
            # A run of text with no delimiter and no line end lies inside one
            # field, and quotes aside every character of it is in the value: a
            # run over the limit is a field over the limit. Raised now, so an
            # endless value is never collected.
            cut = tail.rfind(delimiter)
            if cut >= 0:
                run = len(tail) - cut - 1 - tail.count('"', cut + 1)
            else:
                run += len(tail) - tail.count('"')
            if run > MAX_FIELD_LENGTH:
                raise _FieldTooLong(line)
        if failure is not None:
            raise _DecodeFailure(line, failure)
        if final:
            if pending:
                whole = "".join(pending)
                if "\x00" in whole:
                    raise _DecodeFailure(line, _nul_message(encoding))
                yield whole
            return
        fed += len(chunk)
        chunk = raw.read(_CHUNK)


def _nul_message(encoding: str) -> str:
    """The message for a NUL character in a file declared as ``encoding``."""
    return (
        "the file contains NUL bytes; it is probably UTF-16 or binary, not "
        f"{encoding}; declare its encoding"
    )


def _raise_field_limit() -> None:
    """Make the :mod:`csv` field limit at least :data:`MAX_FIELD_LENGTH`.

    The limit is process-wide in the standard library. It is only ever
    raised here, never lowered, so no other reader in the process starts
    rejecting fields it accepted.
    """
    if csv.field_size_limit() < MAX_FIELD_LENGTH:
        csv.field_size_limit(MAX_FIELD_LENGTH)


def _too_long(row: int, line: int) -> CSVIssue:
    """The ``CSV_FIELD_TOO_LONG`` issue for the record at ``row``."""
    return CSVIssue(
        row,
        line,
        None,
        None,
        "CSV_FIELD_TOO_LONG",
        f"a value is longer than {MAX_FIELD_LENGTH:,} characters (or a quote is never closed)",
    )


def _records(
    raw: ByteReader, name: str, encoding: str, delimiter: str
) -> Iterator[tuple[int, int, list[str]]]:
    """``(row, line, fields)`` for each record, blank lines skipped but counted.

    Raises:
        _Stop: ``CSV_ENCODING`` (from :func:`_lines`),
            ``CSV_MALFORMED`` (bad quoting) or ``CSV_FIELD_TOO_LONG``, naming
            the record being read and the physical line.
    """
    _raise_field_limit()
    reader = csv.reader(_lines(raw, name, encoding, delimiter), delimiter=delimiter, strict=True)
    row = 0
    previous_line = 0
    while True:
        start = previous_line + 1
        try:
            fields = next(reader)
        except StopIteration:
            return
        except _FieldTooLong:
            raise _Stop(_too_long(row + 1, start)) from None
        except _DecodeFailure as exc:
            raise _Stop(
                CSVIssue(row + 1, exc.line, None, None, "CSV_ENCODING", exc.message)
            ) from None
        except csv.Error as exc:
            row += 1
            if "field larger than field limit" in str(exc):
                issue = _too_long(row, start)
            else:
                issue = CSVIssue(row, start, None, None, "CSV_MALFORMED", f"cannot parse: {exc}")
            raise _Stop(issue) from None
        row += 1
        previous_line = reader.line_num
        # Checked here as well as by the csv limit, which another reader in
        # the process may have raised: the same file always gets the same answer.
        if any(len(value) > MAX_FIELD_LENGTH for value in fields):
            raise _Stop(_too_long(row, start))
        if fields:
            yield row, start, fields


def _check_header(
    header: Sequence[str],
    issues: _Collector,
    *,
    required: Collection[str] = (),
    allowed: Collection[str] | None = None,
) -> None:
    """Report blank, duplicate, missing and (when ``allowed`` is set) unexpected names."""
    seen: set[str] = set()
    for index, name in enumerate(header, start=1):
        if not name.strip():
            issues.add(
                CSVIssue(
                    1,
                    1,
                    index,
                    None,
                    "CSV_BLANK_COLUMN",
                    "the column has no name (a trailing delimiter in the header?)",
                )
            )
        elif name in seen:
            issues.add(
                CSVIssue(1, 1, index, name, "CSV_DUPLICATE_COLUMN", "the column name repeats")
            )
        seen.add(name)
    for name in required:
        if name not in seen:
            issues.add(
                CSVIssue(1, 1, None, name, "CSV_MISSING_COLUMN", "the header has no such column")
            )
    if allowed is not None:
        known = set(allowed)
        for index, name in enumerate(header, start=1):
            if name.strip() and name not in known:
                issues.add(
                    CSVIssue(
                        1, 1, index, name, "CSV_UNEXPECTED_COLUMN", "the column is not declared"
                    )
                )


def _field_count(row: int, line: int, got: int, want: int) -> CSVIssue:
    """The issue for a record with ``got`` fields under a ``want``-column header."""
    hint = (
        '; a value probably holds an unquoted delimiter (quote it, e.g. "Acme, Inc.")'
        if got > want
        else ""
    )
    return CSVIssue(
        row,
        line,
        None,
        None,
        "CSV_FIELD_COUNT",
        f"the record has {got} fields but the header has {want}{hint}",
    )


def _scan(
    raw: ByteReader,
    issues: _Collector,
    *,
    encoding: str,
    delimiter: str,
    source: str,
    columns: Sequence[str] | None,
    allow_extra: bool,
    spreadsheet_safe: bool,
    fail_fast: bool,
) -> Iterator[tuple[int, int, list[str]]]:
    """The one reading path of :func:`parse_csv` and :func:`iter_csv`.

    Yields the header first, then each data record that has the header's
    field count, as ``(row, line, fields)``. Problems go to ``issues``.
    With ``fail_fast`` (streaming), the header's problems are raised before
    any record is yielded and a record's problem as soon as it is read;
    otherwise reading continues and problems accumulate. A problem that
    stops the parser (bad bytes, broken quoting) ends the scan either way.
    Both readers therefore report the same problems in the same order;
    the streaming one stops at the first.

    Raises:
        ValueError: an unusable delimiter.
        CSVValidationError: an unknown encoding, or (with ``fail_fast``) the
            first problems found.
    """
    _check_delimiter(delimiter)
    name = _codec_name(encoding, source)
    header: list[str] | None = None
    try:
        for row, line, fields in _records(raw, name, encoding, delimiter):
            if spreadsheet_safe:
                fields = [unescape_spreadsheet_value(value) for value in fields]
            if header is None:
                header = fields
                _check_header(
                    header,
                    issues,
                    required=columns or (),
                    allowed=None if columns is None or allow_extra else columns,
                )
                if fail_fast:
                    issues.raise_if_any(source)
                yield row, line, header
            elif len(fields) != len(header):
                issues.add(_field_count(row, line, len(fields), len(header)))
                if fail_fast:
                    issues.raise_if_any(source)
            else:
                yield row, line, fields
    except _Stop as stop:
        issues.add(stop.issue)
        issues.raise_if_any(source)
    if header is None:
        issues.add(CSVIssue(0, 0, None, None, "CSV_NO_HEADER", "the file has no header row"))
        issues.raise_if_any(source)


def parse_csv(
    data: bytes,
    *,
    encoding: str = "utf-8",
    delimiter: str = ",",
    source: str = "csv",
    columns: Sequence[str] | None = None,
    allow_extra: bool = False,
    spreadsheet_safe: bool = False,
) -> CSVTable:
    """Parse a whole CSV file strictly; see the module docstring for the rules.

    ``columns`` (when given) are the names the header must contain; any other
    name is an error unless ``allow_extra``. ``spreadsheet_safe`` reverses the
    escaping :func:`format_csv` applies for spreadsheets.

    Raises:
        ValueError: an unusable delimiter (more than one character, a quote,
            CR, LF or NUL).
        CSVValidationError: every problem found, with rows and columns.
    """
    issues = _Collector()
    records = list(
        _scan(
            io.BytesIO(data),
            issues,
            encoding=encoding,
            delimiter=delimiter,
            source=source,
            columns=columns,
            allow_extra=allow_extra,
            spreadsheet_safe=spreadsheet_safe,
            fail_fast=False,
        )
    )
    issues.raise_if_any(source)
    header, body = records[0][2], records[1:]
    return CSVTable(
        source=source,
        header=tuple(header),
        rows=tuple(tuple(fields) for _, _, fields in body),
        row_numbers=tuple(row for row, _, _ in body),
        line_numbers=tuple(line for _, line, _ in body),
    )


def iter_csv(
    stream: ByteReader,
    *,
    encoding: str = "utf-8",
    delimiter: str = ",",
    source: str = "csv",
    columns: Sequence[str] | None = None,
    allow_extra: bool = False,
    spreadsheet_safe: bool = False,
) -> Iterator[dict[str, str]]:
    """Stream a CSV from a binary ``stream`` as ``{column: text}`` rows.

    For files too large to hold in memory. The options and checks are those
    of :func:`parse_csv`, and the problems are the same, in the same order,
    with the same rows and lines. The difference: the first problem is
    raised as soon as it is read (the header's before any row), so a caller
    must discard what it built from earlier rows.

    Raises:
        ValueError: an unusable delimiter.
        CSVValidationError: the first problems found.
    """
    records = _scan(
        stream,
        _Collector(),
        encoding=encoding,
        delimiter=delimiter,
        source=source,
        columns=columns,
        allow_extra=allow_extra,
        spreadsheet_safe=spreadsheet_safe,
        fail_fast=True,
    )
    _, _, header = next(records)
    for _, _, fields in records:
        yield dict(zip(header, fields, strict=True))


def encode_csv(text: str, encoding: str = "utf-8", *, spreadsheet_safe: bool = False) -> bytes:
    """The bytes of CSV ``text`` (from :func:`format_csv`) in ``encoding``.

    A UTF-8 file meant for spreadsheets starts with a byte-order mark, so
    Excel detects the encoding; :func:`parse_csv` removes it.

    Raises:
        ValueError: the bytes would not read back as ``text``: the text
            starts with U+FEFF (the reader takes it for a byte-order mark),
            or in a non-Unicode encoding its first bytes look like one.
        UnicodeEncodeError: ``text`` holds characters the encoding lacks.
        LookupError: an unknown encoding.
    """
    name = codecs.lookup(encoding).name
    if text.startswith("﻿"):
        raise ValueError("the first column name starts with U+FEFF, a byte-order mark")
    utf8 = name in ("utf-8", "utf-8-sig")
    data = text.encode("utf-8-sig" if spreadsheet_safe and utf8 else encoding)
    if _foreign_bom(data, name, encoding) is not None:
        raise ValueError(
            f"in {encoding} the file would start like a byte-order mark of another "
            "encoding and would not read back; rename the first column"
        )
    return data


def _has_nonzero_digit(number: str) -> bool:
    """Whether the mantissa of a plain number (the part before ``e``) has a non-zero digit."""
    mantissa = number.lower().partition("e")[0]
    return any(digit in "123456789" for digit in mantissa)


def parse_cell(spec: FeatureSpec, text: str) -> object:
    """The CSV text of one cell as the value :meth:`FeatureSpec.coerce` expects.

    An empty cell is ``None`` (missing, for every dtype), and so is a cell of
    only spaces for every dtype but ``string``. ``float`` and
    ``integer`` accept plain decimal numbers only (``1200``, ``-3.5``,
    ``2e3``): no thousands separators, currency symbols, ``nan`` or ``inf``,
    so ``"1,200"`` is an error rather than a guess. A ``float`` must fit a
    double: ``1e400`` (which would become ``inf``) and a non-zero ``1e-400``
    (which would become ``0.0``) are errors. An ``integer`` written as
    ``12.0`` or ``1.2e3`` is accepted when it is exactly whole and below
    10**19. ``boolean`` accepts ``true`` and ``false`` in any case. Other
    dtypes keep the text; categoricals are matched by the schema.

    Raises:
        SafeValueError: the text is not a value of the dtype.
    """
    if text == "" or (spec.dtype != "string" and not text.strip()):
        # Missing, as FeatureSpec.is_missing has it: the missing policy applies.
        return None
    if spec.dtype == "float":
        value = text.strip()
        if not _FLOAT.fullmatch(value):
            raise SafeValueError("expected a plain number (no separators, symbols or nan)")
        real = float(value)
        if not math.isfinite(real):
            # 1e400 would become inf, which is refused when written as text.
            raise SafeValueError("the number is too large for a float")
        if real == 0.0 and _has_nonzero_digit(value):
            # 1e-400 would silently become 0.0. The mantissa is checked rather
            # than Decimal(value), which raises or rounds for extreme exponents.
            raise SafeValueError("the number is too small for a float (it would read as 0)")
        return real
    if spec.dtype == "integer":
        value = text.strip()
        if _INTEGER.fullmatch(value):
            return int(value)
        if _FLOAT.fullmatch(value):
            # Exact decimal arithmetic: a float would round 9007199254740993.0
            # and accept 1.0000000000000001 as 1.
            try:
                number = Decimal(value)
            except ArithmeticError:  # decimal.InvalidOperation: an exponent out of range
                raise SafeValueError("expected a whole number") from None
            if number.adjusted() < _MAX_INTEGER_DIGITS and number == number.to_integral_value():
                return int(number)
        raise SafeValueError("expected a whole number")
    if spec.dtype == "boolean":
        found = _BOOLEANS.get(text.strip().casefold())
        if found is None:
            raise SafeValueError("expected true or false")
        return found
    return text


def validate_csv(
    table: CSVTable, schema: FeatureSchema, *, as_of: datetime | None = None
) -> ValidatedFrame:
    """Check ``table`` against ``schema`` and return its typed rows.

    The header must hold the entity key, every feature and the event time
    (which may be absent when ``as_of`` is given); undeclared columns are
    errors unless ``schema.extra_columns == "ignore"``. Then every cell is
    typed with :func:`parse_cell` and the rows go through
    :meth:`FeatureSchema.validate_rows`.

    Raises:
        CSVValidationError: every problem, with its row, column and code
            (``INVALID_VALUE``, ``UNKNOWN_CATEGORY``, ``MISSING_VALUE``, ...).
    """
    issues = _Collector()
    names = [spec.name for spec in schema.features]
    required = [schema.entity_key, *names]
    if as_of is None:
        required.append(schema.event_time)
    declared = {schema.entity_key, schema.event_time, *names}
    _check_header(
        table.header,
        issues,
        required=required,
        allowed=declared if schema.extra_columns == "reject" else None,
    )
    issues.raise_if_any(table.source)

    specs = {spec.name: spec for spec in schema.features}
    typed_rows: list[dict[str, object]] = []
    parse_failed: set[tuple[int, str]] = set()
    for index, record in enumerate(table.records()):
        typed: dict[str, object] = {}
        for name, text in record.items():
            spec = specs.get(name)
            if spec is None:
                typed[name] = None if text == "" else text
                continue
            try:
                typed[name] = parse_cell(spec, text)
            except ValueError as exc:
                parse_failed.add((index, name))
                issues.add(_value_issue(table, index, name, "INVALID_VALUE", str(exc), safe=True))
                typed[name] = None
        typed_rows.append(typed)
    try:
        frame = schema.validate_rows(typed_rows, as_of=as_of)
    except FeatureValidationError as exc:
        for found in exc.issues:
            if (found.row, found.field) in parse_failed:
                continue
            issues.add(
                _value_issue(table, found.row, found.field, found.code, found.message, found.safe)
            )
        issues.issues.sort(key=lambda i: (i.row, i.column or 0))
        issues.raise_if_any(table.source)
        raise  # pragma: no cover - validate_rows raises only with issues
    issues.raise_if_any(table.source)
    return frame


def _value_issue(
    table: CSVTable, index: int, name: str, code: str, message: str, safe: bool
) -> CSVIssue:
    """The issue for data row ``index`` (0-based) and column ``name``."""
    return CSVIssue(
        table.row_numbers[index],
        table.line_numbers[index],
        table.column_number(name),
        name,
        code,
        message,
        safe,
    )


def escape_spreadsheet_value(value: str) -> str:
    """``value`` with a leading ``'`` if a spreadsheet would run it as a formula.

    A value starting with ``=``, ``+``, ``-``, ``@``, a tab or a carriage
    return is prefixed, unless it is a plain number (``-5``, ``+1.5e3``),
    which a spreadsheet reads as a number, not a formula. A value starting
    with ``'`` is prefixed too, so :func:`unescape_spreadsheet_value` can
    always undo the escaping.
    """
    if not value:
        return value
    first = value[0]
    if first == "'" or (first in _FORMULA_STARTS and not _FLOAT.fullmatch(value)):
        return "'" + value
    return value


def unescape_spreadsheet_value(value: str) -> str:
    """Undo :func:`escape_spreadsheet_value`: drop one leading ``'``."""
    return value[1:] if value.startswith("'") else value


def _cell(value: object, column: str, row: int) -> str:
    """The CSV text of ``value``: the form :func:`parse_cell` reads back.

    Raises:
        ValueError: a non-finite float, a NUL character, or an unsupported type.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float | Decimal):
        if not value.is_finite() if isinstance(value, Decimal) else not math.isfinite(value):
            raise ValueError(f"row {row}, {column!r}: numbers must be finite")
        return repr(value) if isinstance(value, float) else str(value)
    if isinstance(value, date):  # a datetime is a date too
        return value.isoformat()
    if isinstance(value, str):
        if "\x00" in value:
            raise ValueError(f"row {row}, {column!r}: text cannot hold NUL characters")
        return value
    raise ValueError(f"row {row}, {column!r}: cannot write a {type(value).__name__}")


def format_csv(
    columns: Sequence[str],
    rows: Sequence[Mapping[str, object]],
    *,
    spreadsheet_safe: bool,
    delimiter: str = ",",
) -> str:
    """The CSV text of ``rows`` under the header ``columns``.

    Each row must hold exactly the ``columns`` (a value is never silently
    dropped). ``None`` and ``""`` are written as an empty cell, which reads
    back as missing. ``spreadsheet_safe`` must be chosen by the caller: true
    for a file a person opens in a spreadsheet (formula-like text is
    escaped), false for a file a program reads (values verbatim).

    Raises:
        ValueError: blank or duplicate columns, a row with a missing or
            unknown key, a value that cannot be written, or an unusable
            delimiter. Every refusal matches a reader rejection
            (``CSV_NO_HEADER``, ``CSV_BLANK_COLUMN``, ...): what is written
            reads back.
    """
    _check_delimiter(delimiter)
    if not columns:
        raise ValueError("at least one column is needed (the reader rejects CSV_NO_HEADER)")
    if any(not name.strip() for name in columns):
        raise ValueError("column names must be non-blank (the reader rejects CSV_BLANK_COLUMN)")
    if len(set(columns)) != len(columns):
        raise ValueError("duplicate column names")
    known = set(columns)
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, delimiter=delimiter, lineterminator="\r\n", strict=True)

    def prepare(text: str) -> str:
        """``text`` escaped for spreadsheets when ``spreadsheet_safe``."""
        return escape_spreadsheet_value(text) if spreadsheet_safe else text

    header = []
    for name in columns:
        text = prepare(_cell(name, name, 0))  # NUL check, as for values
        if len(text) > MAX_FIELD_LENGTH:
            raise ValueError(f"column name is longer than {MAX_FIELD_LENGTH:,} characters")
        header.append(text)
    writer.writerow(header)
    for number, row in enumerate(rows, start=1):
        unknown = [key for key in row if key not in known]
        if unknown:
            raise ValueError(f"row {number}: {sorted(unknown)} not in the columns")
        cells = []
        for name in columns:
            if name not in row:
                raise ValueError(f"row {number} has no value for {name!r}")
            value = row[name]
            text = _cell(value, name, number)
            text = prepare(text) if isinstance(value, str) else text
            if len(text) > MAX_FIELD_LENGTH:
                # The reader would reject it (CSV_FIELD_TOO_LONG): fail before writing.
                raise ValueError(
                    f"row {number}, {name!r}: the value is longer than "
                    f"{MAX_FIELD_LENGTH:,} characters"
                )
            cells.append(text)
        writer.writerow(cells)
    return buffer.getvalue()
