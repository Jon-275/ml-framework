"""Strict CSV reading, schema validation and safe writing (INT-13)."""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ml_contracts import ErrorEnvelope, FeatureSchema, FeatureSpec
from ml_contracts.csv_format import (
    MAX_FIELD_LENGTH,
    CSVValidationError,
    encode_csv,
    escape_spreadsheet_value,
    format_csv,
    iter_csv,
    parse_csv,
    unescape_spreadsheet_value,
    validate_csv,
)
from ml_contracts.features import FeatureDtype

AT = datetime(2026, 11, 1, tzinfo=UTC)
HEADER = "account_id,name,industry,employees,as_of\n"


def schema(**overrides: Any) -> FeatureSchema:
    """The test FeatureSchema, with ``overrides`` applied."""
    features = overrides.pop(
        "features",
        (
            FeatureSpec(name="name", dtype="string"),
            FeatureSpec(
                name="industry", dtype="categorical", allowed_values=("software", "retail")
            ),
            FeatureSpec(name="employees", dtype="integer"),
        ),
    )
    return FeatureSchema(
        schema_id="accounts.v1",
        features=features,
        entity_key="account_id",
        event_time="as_of",
        **overrides,
    )


def codes(error: CSVValidationError) -> list[str]:
    """The issue codes of ``error``, in order."""
    return [issue.code for issue in error.issues]


class TestStructure:
    """Header and field-count checks; quoting, newlines, CRLF and BOM."""

    def test_unquoted_comma_is_reported_not_shifted(self) -> None:
        """Unquoted comma is reported not shifted."""
        data = (HEADER + "A1,Acme, Inc.,software,120,2026-11-01T00:00:00+00:00\n").encode()
        with pytest.raises(CSVValidationError) as caught:
            parse_csv(data, source="accounts.csv")
        (issue,) = caught.value.issues
        assert issue.code == "CSV_FIELD_COUNT"
        assert (issue.row, issue.line) == (2, 2)
        assert "6 fields" in issue.message and "header has 5" in issue.message
        assert "accounts.csv" in str(caught.value)

    def test_short_row_is_reported_not_padded(self) -> None:
        """Short row is reported not padded."""
        data = b"id,name,industry\nA1,Acme,software\nA2,Beta\n"
        with pytest.raises(CSVValidationError) as caught:
            parse_csv(data)
        (issue,) = caught.value.issues
        assert (issue.code, issue.row, issue.line) == ("CSV_FIELD_COUNT", 3, 3)

    def test_every_bad_row_is_reported(self) -> None:
        """Every bad row is reported."""
        data = b"id,name\nA1,Acme,x\nA2,Beta\nA3\n"
        with pytest.raises(CSVValidationError) as caught:
            parse_csv(data)
        assert [(i.code, i.row) for i in caught.value.issues] == [
            ("CSV_FIELD_COUNT", 2),
            ("CSV_FIELD_COUNT", 4),
        ]

    def test_quoted_comma_and_embedded_newlines_parse(self) -> None:
        """Quoted comma and embedded newlines parse."""
        data = b'id,name,notes\nA1,"Acme, Inc.","line one\nline two"\nA2,"Beta ""B""",\n'
        table = parse_csv(data)
        assert table.records() == [
            {"id": "A1", "name": "Acme, Inc.", "notes": "line one\nline two"},
            {"id": "A2", "name": 'Beta "B"', "notes": ""},
        ]
        # The second record starts on physical line 4, after the embedded newline.
        assert table.row_numbers == (2, 3)
        assert table.line_numbers == (2, 4)

    def test_row_numbers_count_lines_after_a_multiline_record(self) -> None:
        """Row numbers count lines after a multiline record."""
        data = b'id,name\nA1,"two\nlines"\nA2\n'
        with pytest.raises(CSVValidationError) as caught:
            parse_csv(data)
        (issue,) = caught.value.issues
        assert (issue.row, issue.line) == (3, 4)

    def test_crlf_and_bom(self) -> None:
        """Crlf and bom."""
        data = b'\xef\xbb\xbfid,name\r\nA1,"Acme\r\nGroup"\r\nA2,Beta\r\n'
        table = parse_csv(data)
        assert table.header == ("id", "name")
        assert table.records() == [
            {"id": "A1", "name": "Acme\r\nGroup"},
            {"id": "A2", "name": "Beta"},
        ]

    def test_blank_lines_are_skipped_but_counted(self) -> None:
        """Blank lines are skipped but counted."""
        table = parse_csv(b"id,name\n\nA1,Acme\n\n")
        assert table.records() == [{"id": "A1", "name": "Acme"}]
        assert table.row_numbers == (3,)

    def test_unclosed_quote_is_malformed(self) -> None:
        """Unclosed quote is malformed."""
        with pytest.raises(CSVValidationError) as caught:
            parse_csv(b'id,name\nA1,"Acme\n')
        assert codes(caught.value) == ["CSV_MALFORMED"]

    def test_text_after_closing_quote_is_malformed(self) -> None:
        """Text after closing quote is malformed."""
        with pytest.raises(CSVValidationError) as caught:
            parse_csv(b'id,name\nA1,"Acme"Inc\n')
        (issue,) = caught.value.issues
        assert (issue.code, issue.row) == ("CSV_MALFORMED", 2)

    @pytest.mark.parametrize("data", [b"", b"\xef\xbb\xbf", b"\n\n"])
    def test_no_header(self, data: bytes) -> None:
        """No header."""
        with pytest.raises(CSVValidationError) as caught:
            parse_csv(data)
        assert codes(caught.value) == ["CSV_NO_HEADER"]

    def test_duplicate_column_is_rejected(self) -> None:
        """Duplicate column is rejected."""
        with pytest.raises(CSVValidationError) as caught:
            parse_csv(b"id,name,name\nA1,a,b\n")
        (issue,) = caught.value.issues
        assert (issue.code, issue.row, issue.column, issue.field) == (
            "CSV_DUPLICATE_COLUMN",
            1,
            3,
            "name",
        )

    def test_blank_column_name_is_rejected(self) -> None:
        """Blank column name is rejected."""
        with pytest.raises(CSVValidationError) as caught:
            parse_csv(b"id,name,\nA1,a,\n")
        (issue,) = caught.value.issues
        assert (issue.code, issue.column) == ("CSV_BLANK_COLUMN", 3)

    def test_declared_columns_must_match(self) -> None:
        """Declared columns must match."""
        with pytest.raises(CSVValidationError) as caught:
            parse_csv(b"id,nmae,extra\nA1,a,b\n", columns=("id", "name"))
        assert sorted((i.code, i.field) for i in caught.value.issues) == [
            ("CSV_MISSING_COLUMN", "name"),
            ("CSV_UNEXPECTED_COLUMN", "extra"),
            ("CSV_UNEXPECTED_COLUMN", "nmae"),
        ]
        extra = parse_csv(b"id,name,extra\nA1,a,b\n", columns=("id", "name"), allow_extra=True)
        assert extra.header == ("id", "name", "extra")

    def test_semicolon_delimiter(self) -> None:
        """Semicolon delimiter."""
        table = parse_csv(b"id;revenue\nA1;1,5\n", delimiter=";")
        assert table.records() == [{"id": "A1", "revenue": "1,5"}]

    def test_earlier_problems_are_kept_when_parsing_stops(self) -> None:
        """A short row before an unclosed quote is reported with it."""
        with pytest.raises(CSVValidationError) as caught:
            parse_csv(b'id,name\nA1\nA2,"open\n')
        assert [(i.code, i.row) for i in caught.value.issues] == [
            ("CSV_FIELD_COUNT", 2),
            ("CSV_MALFORMED", 3),
        ]

    def test_field_limit_does_not_depend_on_the_process_setting(self) -> None:
        """A field over MAX_FIELD_LENGTH fails even if the csv limit was raised elsewhere."""
        previous = csv.field_size_limit(MAX_FIELD_LENGTH * 4)
        try:
            data = b"a\n" + b"x" * (MAX_FIELD_LENGTH + 1) + b"\n"
            with pytest.raises(CSVValidationError) as caught:
                parse_csv(data)
            assert caught.value.codes == ("CSV_FIELD_TOO_LONG",)
            with pytest.raises(CSVValidationError) as streamed:
                list(iter_csv(io.BytesIO(data)))
            assert streamed.value.codes == ("CSV_FIELD_TOO_LONG",)
        finally:
            csv.field_size_limit(previous)

    def test_issue_count_is_bounded(self) -> None:
        """Issue count is bounded."""
        data = b"a,b\n" + b"1\n" * 5000
        with pytest.raises(CSVValidationError) as caught:
            parse_csv(data)
        assert len(caught.value.issues) == 1001
        assert caught.value.issues[-1].code == "CSV_TOO_MANY_ISSUES"


class TestEncoding:
    """The declared encoding is used and fails clearly when wrong."""

    def test_invalid_utf8_fails_with_its_line(self) -> None:
        """Invalid utf8 fails with its line."""
        data = "id,name\nA1,Acme\nA2,Café\n".encode("cp1252")
        with pytest.raises(CSVValidationError) as caught:
            parse_csv(data, source="crm.csv")
        (issue,) = caught.value.issues
        assert (issue.code, issue.line) == ("CSV_ENCODING", 3)
        assert "utf-8" in issue.message and "encoding" in issue.message
        assert issue.safe

    def test_declared_encoding_is_used(self) -> None:
        """Declared encoding is used."""
        data = "id,name\nA2,Café\n".encode("cp1252")
        assert parse_csv(data, encoding="cp1252").records() == [{"id": "A2", "name": "Café"}]

    def test_unknown_encoding_fails_clearly(self) -> None:
        """Unknown encoding fails clearly."""
        with pytest.raises(CSVValidationError) as caught:
            parse_csv(b"id\n1\n", encoding="utf-9")
        (issue,) = caught.value.issues
        assert issue.code == "CSV_ENCODING" and "utf-9" in issue.message

    def test_utf16_declared_as_utf8_fails(self) -> None:
        """Utf16 declared as utf8 fails."""
        data = "id,name\nA1,Acme\n".encode("utf-16")
        with pytest.raises(CSVValidationError) as caught:
            parse_csv(data)
        assert codes(caught.value) == ["CSV_ENCODING"]
        assert "UTF-16" in caught.value.issues[0].message

    def test_utf16_without_bom_is_caught_by_nul_bytes(self) -> None:
        """Utf16 without bom is caught by nul bytes."""
        data = "id,name\nA1,Acme\n".encode("utf-16-le")
        with pytest.raises(CSVValidationError) as caught:
            parse_csv(data)
        assert codes(caught.value) == ["CSV_ENCODING"]
        assert "NUL" in caught.value.issues[0].message

    def test_utf16_declared_is_read(self) -> None:
        """Utf16 declared is read."""
        data = "id,name\nA1,Acme\n".encode("utf-16")
        assert parse_csv(data, encoding="utf-16").records() == [{"id": "A1", "name": "Acme"}]

    def test_utf8_bom_under_another_encoding_fails(self) -> None:
        """Utf8 bom under another encoding fails."""
        with pytest.raises(CSVValidationError) as caught:
            parse_csv(b"\xef\xbb\xbfid\n1\n", encoding="cp1252")
        (issue,) = caught.value.issues
        assert issue.code == "CSV_ENCODING" and "byte-order mark" in issue.message


class TestSchemaValidation:
    """Typed checks against a FeatureSchema, with rows and columns."""

    def test_valid_file_becomes_a_validated_frame(self) -> None:
        """Valid file becomes a validated frame."""
        data = (
            HEADER
            + 'A1,"Acme, Inc.",SOFTWARE,120,2026-11-01T00:00:00+00:00\n'
            + 'A2,"Beta\nCorp",retail,40,2026-11-01T00:00:00+00:00\n'
        ).encode()
        frame = validate_csv(parse_csv(data), schema())
        assert frame.entity_keys == ("A1", "A2")
        assert frame.column("name") == ("Acme, Inc.", "Beta\nCorp")
        assert frame.column("industry") == ("software", "retail")
        assert frame.column("employees") == (120, 40)

    def test_wrong_type_reports_row_and_column(self) -> None:
        """Wrong type reports row and column."""
        data = (
            HEADER
            + "A1,Acme,software,120,2026-11-01T00:00:00+00:00\n"
            + "A2,Beta,retail,forty,2026-11-01T00:00:00+00:00\n"
            + "A3,Gamma,grocery,1 200,2026-11-01T00:00:00+00:00\n"
        ).encode()
        with pytest.raises(CSVValidationError) as caught:
            validate_csv(parse_csv(data), schema())
        found = [(i.code, i.row, i.column, i.field) for i in caught.value.issues]
        assert found == [
            ("INVALID_VALUE", 3, 4, "employees"),
            ("UNKNOWN_CATEGORY", 4, 3, "industry"),
            ("INVALID_VALUE", 4, 4, "employees"),
        ]
        assert "row 3, column 4 (employees)" in str(caught.value)

    def test_missing_value_and_key(self) -> None:
        """Missing value and key."""
        data = (HEADER + ",Acme,software,,2026-11-01T00:00:00+00:00\n").encode()
        with pytest.raises(CSVValidationError) as caught:
            validate_csv(parse_csv(data), schema())
        assert [(i.code, i.column) for i in caught.value.issues] == [
            ("MISSING_ENTITY_KEY", 1),
            ("MISSING_VALUE", 4),
        ]

    def test_header_must_match_schema(self) -> None:
        """Header must match schema."""
        data = b"account_id,name,industry,employes,as_of\n"
        with pytest.raises(CSVValidationError) as caught:
            validate_csv(parse_csv(data), schema())
        assert sorted((i.code, i.field) for i in caught.value.issues) == [
            ("CSV_MISSING_COLUMN", "employees"),
            ("CSV_UNEXPECTED_COLUMN", "employes"),
        ]

    def test_extra_columns_follow_the_schema(self) -> None:
        """Extra columns follow the schema."""
        header = HEADER.rstrip("\n") + ",owner\n"
        data = (header + "A1,Acme,software,1,2026-11-01T00:00:00Z,jo\n").encode()
        with pytest.raises(CSVValidationError):
            validate_csv(parse_csv(data), schema())
        frame = validate_csv(parse_csv(data), schema(extra_columns="ignore"))
        assert frame.entity_keys == ("A1",)

    def test_event_time_column_optional_with_as_of(self) -> None:
        """Event time column optional with as of."""
        data = b"account_id,name,industry,employees\nA1,Acme,software,5\n"
        with pytest.raises(CSVValidationError) as caught:
            validate_csv(parse_csv(data), schema())
        assert codes(caught.value) == ["CSV_MISSING_COLUMN"]
        assert validate_csv(parse_csv(data), schema(), as_of=AT).event_times == (AT,)

    @pytest.mark.parametrize(
        ("dtype", "text", "expected"),
        [
            ("float", "1.5", 1.5),
            ("float", "-2e3", -2000.0),
            ("float", " 3 ", 3.0),
            ("integer", "42", 42),
            ("integer", "-7", -7),
            ("integer", "12.0", 12),
            ("integer", "1.2e3", 1200),
            ("integer", "9007199254740993", 9007199254740993),
            ("integer", "9007199254740993.0", 9007199254740993),
            ("boolean", "TRUE", True),
            ("boolean", "false", False),
        ],
    )
    def test_text_is_typed_by_dtype(self, dtype: FeatureDtype, text: str, expected: object) -> None:
        """Text is typed by dtype."""
        spec = FeatureSpec(name="v", dtype=dtype)
        frame = validate_csv(
            parse_csv(f"account_id,v\nA1,{text}\n".encode()),
            schema(features=(spec,)),
            as_of=AT,
        )
        assert frame.column("v") == (expected,)

    @pytest.mark.parametrize(
        ("dtype", "text"),
        [
            ("float", "nan"),
            ("float", "inf"),
            ("float", "1,200"),
            ("float", "$5"),
            ("float", "1_000"),
            ("integer", "12.5"),
            ("integer", "1e400"),
            ("integer", "1.0000000000000001"),
            ("integer", "1e999999999"),
            ("integer", "1e999999999999999999999999999999999999"),
            ("float", "1e999999999999999999999999999999999999"),
            ("boolean", "yes"),
            ("boolean", "1"),
        ],
    )
    def test_text_that_is_not_the_dtype_is_rejected(self, dtype: FeatureDtype, text: str) -> None:
        """Text that is not the dtype is rejected."""
        spec = FeatureSpec(name="v", dtype=dtype)
        data = f'account_id,v\nA1,"{text}"\n'.encode()
        with pytest.raises(CSVValidationError) as caught:
            validate_csv(parse_csv(data), schema(features=(spec,)), as_of=AT)
        (issue,) = caught.value.issues
        assert (issue.code, issue.row, issue.column) == ("INVALID_VALUE", 2, 2)

    def test_empty_cell_follows_missing_policy(self) -> None:
        """Empty cell follows missing policy."""
        features = (
            FeatureSpec(name="fit", dtype="float", missing="keep"),
            FeatureSpec(name="seats", dtype="integer", missing="fill", fill_value=10),
            FeatureSpec(name="note", dtype="string", missing="keep"),
        )
        frame = validate_csv(
            parse_csv(b"account_id,fit,seats,note\nA1,,,\n"), schema(features=features), as_of=AT
        )
        assert next(frame.rows()) == {"fit": None, "seats": 10, "note": None}

    def test_blank_cell_follows_missing_policy_except_for_text(self) -> None:
        """A cell of spaces is missing for non-text features; text keeps it."""
        features = (
            FeatureSpec(name="fit", dtype="float", missing="keep"),
            FeatureSpec(name="seats", dtype="integer", missing="fill", fill_value=10),
            FeatureSpec(name="ok", dtype="boolean", missing="keep"),
            FeatureSpec(name="note", dtype="string"),
        )
        frame = validate_csv(
            parse_csv(b"account_id,fit,seats,ok,note\nA1, ,  ,\t, \n"),
            schema(features=features),
            as_of=AT,
        )
        assert next(frame.rows()) == {"fit": None, "seats": 10, "ok": None, "note": " "}

    def test_envelopes_never_quote_unsafe_values(self) -> None:
        """Envelopes never quote unsafe values."""
        data = (HEADER + "A1,Acme,secret-industry,5,2026-11-01T00:00:00Z\n").encode()
        with pytest.raises(CSVValidationError) as caught:
            validate_csv(parse_csv(data), schema())
        (envelope,) = caught.value.envelopes(request_id="r1")
        assert isinstance(envelope, ErrorEnvelope)
        assert envelope.code == "UNKNOWN_CATEGORY"
        assert envelope.field == "rows[2].industry"
        assert "secret" not in envelope.message


class TestStreaming:
    """iter_csv, the streaming reader for large files, and its parity with parse_csv."""

    def test_yields_records_with_declared_columns(self) -> None:
        """Yields records; extra columns are allowed when asked."""
        stream = io.BytesIO(b'id,name\r\nA1,"Acme, Inc."\r\n')
        rows = list(iter_csv(stream, columns=("id",), allow_extra=True))
        assert rows == [{"id": "A1", "name": "Acme, Inc."}]

    def test_raises_on_first_ragged_row(self) -> None:
        """Raises on first ragged row."""
        with pytest.raises(CSVValidationError) as caught:
            list(iter_csv(io.BytesIO(b"id,name\nA1,Acme, Inc.\n"), source="census"))
        assert codes(caught.value) == ["CSV_FIELD_COUNT"]
        assert caught.value.source == "census"

    def test_missing_declared_column(self) -> None:
        """Missing declared column."""
        with pytest.raises(CSVValidationError) as caught:
            list(iter_csv(io.BytesIO(b"id\nA1\n"), columns=("id", "naics")))
        assert codes(caught.value) == ["CSV_MISSING_COLUMN"]

    def test_decode_error_names_its_row_and_line(self) -> None:
        """Bad bytes on line 3 are reported on row 3, line 3, not where decoding read ahead."""
        data = b"id,name\nA1,Acme\nA2,Caf\xe9\n"
        with pytest.raises(CSVValidationError) as streamed:
            list(iter_csv(io.BytesIO(data)))
        (issue,) = streamed.value.issues
        assert (issue.code, issue.row, issue.line) == ("CSV_ENCODING", 3, 3)
        assert "offset 22" in issue.message

    @pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
    def test_decode_error_far_past_the_first_buffer(self, encoding: str) -> None:
        """Bad bytes over 64 KiB in, after a multi-line record, are reported on their own line."""
        good = "id,note\n" + 'A0,"two\nlines"\n' + "".join(f"A{i},ok\n" for i in range(1, 12000))
        bad_line = good.count("\n") + 1  # the line after the good ones
        prefix = good.encode(encoding)
        assert len(prefix) > 64 * 1024  # past the first 8 KiB and the reader's 64 KiB chunk
        # An invalid sequence in each encoding: a lone continuation byte, a lone low surrogate.
        tail = b"Z9,\x80x\n" if encoding == "utf-8" else "Z9,".encode("utf-16-le") + b"\x00\xdc"
        data = prefix + tail
        with pytest.raises(CSVValidationError) as whole:
            parse_csv(data, encoding=encoding)
        with pytest.raises(CSVValidationError) as streamed:
            list(iter_csv(io.BytesIO(data), encoding=encoding))
        for error in (whole.value, streamed.value):
            (issue,) = error.issues
            assert (issue.code, issue.line, issue.row) == ("CSV_ENCODING", bad_line, bad_line - 1)

    @pytest.mark.parametrize("shift", range(4))
    @pytest.mark.parametrize("ending", ["\n", "\r\n"])
    def test_characters_and_line_endings_split_across_chunks(self, shift: int, ending: str) -> None:
        """A multi-byte character or a CRLF across a 64 KiB chunk edge reads intact."""
        filler = "x" * (64 * 1024 - 5 - shift)
        text = f"id{ending}{filler}{ending}é€{ending}" + f"zz{ending}" * 3
        table = parse_csv(text.encode())
        assert [r["id"] for r in table.records()] == [filler, "é€", "zz", "zz", "zz"]
        assert table.line_numbers == (2, 3, 4, 5, 6)
        assert list(iter_csv(io.BytesIO(text.encode()))) == table.records()

    def test_an_endless_line_fails_without_being_buffered(self) -> None:
        """A field longer than the limit fails while reading, not after collecting the line."""

        class Endless(io.RawIOBase):
            """A stream of ``x`` that never ends; fails the test if read too far."""

            def __init__(self) -> None:
                """Count the bytes handed out."""
                self.served = 0

            def readable(self) -> bool:
                """It is readable."""
                return True

            def readinto(self, buffer: Any) -> int:
                """Fill ``buffer`` with ``x``, the header first."""
                if self.served > 8 * MAX_FIELD_LENGTH:
                    raise AssertionError("the reader kept buffering an endless line")
                data = (b"id,note\n" if self.served == 0 else b"") + b"x" * 4096
                size = min(len(buffer), len(data))
                buffer[:size] = data[:size]
                self.served += size
                return size

        stream = Endless()
        with pytest.raises(CSVValidationError) as caught:
            list(iter_csv(io.BufferedReader(stream)))
        (issue,) = caught.value.issues
        assert (issue.code, issue.row, issue.line) == ("CSV_FIELD_TOO_LONG", 2, 2)
        assert stream.served < MAX_FIELD_LENGTH + 4 * 64 * 1024

    def test_many_fields_on_one_long_line_are_fine(self) -> None:
        """Fields under the limit on a line over it are read (the bound is per field)."""
        value = "y" * (MAX_FIELD_LENGTH // 2)
        data = f"a,b,c\n{value},{value},{value}\n".encode()
        assert parse_csv(data).records() == [{"a": value, "b": value, "c": value}]

    def test_nul_in_the_header_fails_in_both_readers(self) -> None:
        """The header gets the NUL check too, before any row is yielded."""
        data = b"id,bad\x00name\nA1,value\n"
        with pytest.raises(CSVValidationError) as whole:
            parse_csv(data)
        with pytest.raises(CSVValidationError) as streamed:
            next(iter_csv(io.BytesIO(data)))
        assert whole.value.issues == streamed.value.issues
        assert whole.value.codes == ("CSV_ENCODING",)
        assert whole.value.issues[0].line == 1

    def test_spreadsheet_escaping_is_reversed_when_streaming(self) -> None:
        """iter_csv takes the same spreadsheet_safe option as parse_csv."""
        text = format_csv(("'id",), [{"'id": "=1"}], spreadsheet_safe=True)
        assert list(iter_csv(io.BytesIO(text.encode()), spreadsheet_safe=True)) == [{"'id": "=1"}]

    @pytest.mark.parametrize(
        "data",
        [
            b"",
            b"\n\n",
            b"id,id\nA1,A2\n",
            b"id,\nA1,\n",
            b'id,name\nA1,"open\n',
            b"id,name\nA1\nA2,b,c\n",
            b"\xff\xfeid\n",
            b"id\r\nA1\r\n\r\nA2\r\n",
            b"id\rA1\rA2\r",
            b"\xef\xbb\xbfid,name\nA1,x\n",
        ],
    )
    def test_both_readers_agree(self, data: bytes) -> None:
        """The streaming reader raises parse_csv's first problems, or yields its rows."""
        assert_readers_agree(data, encoding="utf-8")


def assert_readers_agree(data: bytes, **options: Any) -> None:
    """``parse_csv`` and ``iter_csv`` give the same rows, or ``iter_csv`` the first problems."""
    try:
        table = parse_csv(data, **options)
    except CSVValidationError as whole:
        with pytest.raises(CSVValidationError) as streamed:
            list(iter_csv(io.BytesIO(data), **options))
        issues = streamed.value.issues
        assert issues == whole.issues[: len(issues)]
        assert streamed.value.source == whole.source
        return
    assert list(iter_csv(io.BytesIO(data), **options)) == table.records()


class TestWriting:
    """format_csv quoting, formula escaping and value forms."""

    def test_round_trip_of_hostile_values(self) -> None:
        """Round trip of hostile values."""
        rows = [
            {"id": "A1", "name": "Acme, Inc.", "note": 'say "hi"\nnext line'},
            {"id": "A2", "name": '=HYPERLINK("x")', "note": "\r\n"},
        ]
        text = format_csv(("id", "name", "note"), rows, spreadsheet_safe=False)
        assert text.startswith("id,name,note\r\n")
        assert parse_csv(text.encode()).records() == rows

    @pytest.mark.parametrize(
        ("value", "escaped"),
        [
            ("=1+1", "'=1+1"),
            ("+cmd", "'+cmd"),
            ("-2+3", "'-2+3"),
            ("@SUM(A1)", "'@SUM(A1)"),
            ("\tx", "'\tx"),
            ("\rx", "'\rx"),
            ("'quoted", "''quoted"),
            ("-5", "-5"),
            ("+1.5e3", "+1.5e3"),
            ("Acme", "Acme"),
            ("", ""),
        ],
    )
    def test_spreadsheet_escaping(self, value: str, escaped: str) -> None:
        """Spreadsheet escaping."""
        assert escape_spreadsheet_value(value) == escaped
        assert unescape_spreadsheet_value(escaped) == value

    def test_spreadsheet_mode_escapes_and_reads_back(self) -> None:
        """Spreadsheet mode escapes and reads back."""
        rows = [{"id": "A1", "name": "=cmd|' /C calc'!A0", "delta": -5}]
        text = format_csv(("id", "name", "delta"), rows, spreadsheet_safe=True)
        assert "'=cmd" in text
        assert ",-5\r\n" in text
        back = parse_csv(text.encode(), spreadsheet_safe=True).records()
        assert back == [{"id": "A1", "name": "=cmd|' /C calc'!A0", "delta": "-5"}]

    def test_machine_mode_writes_values_verbatim(self) -> None:
        """Machine mode writes values verbatim."""
        text = format_csv(("f",), [{"f": "=1+1"}], spreadsheet_safe=False)
        assert text == "f\r\n=1+1\r\n"

    def test_unknown_and_missing_keys_are_errors(self) -> None:
        """Unknown and missing keys are errors."""
        with pytest.raises(ValueError, match="not in the columns"):
            format_csv(("id",), [{"id": "A1", "name": "x"}], spreadsheet_safe=False)
        with pytest.raises(ValueError, match="row 1 has no value for 'name'"):
            format_csv(("id", "name"), [{"id": "A1"}], spreadsheet_safe=False)

    def test_long_fields_round_trip_up_to_the_limit(self) -> None:
        """Long fields round trip up to the limit."""
        long = "x" * MAX_FIELD_LENGTH
        text = format_csv(("a",), [{"a": long}], spreadsheet_safe=False)
        assert parse_csv(text.encode()).records() == [{"a": long}]
        with pytest.raises(ValueError, match="longer than"):
            format_csv(("a",), [{"a": long + "x"}], spreadsheet_safe=False)
        with pytest.raises(CSVValidationError) as caught:
            parse_csv(f"a\n{long}x\n".encode())
        (issue,) = caught.value.issues
        assert (issue.code, issue.row) == ("CSV_FIELD_TOO_LONG", 2)

    @pytest.mark.parametrize("columns", [(), ("",), (" ",), ("id", "\t")])
    def test_empty_or_blank_columns_are_refused(self, columns: tuple[str, ...]) -> None:
        """A header the reader would reject (CSV_NO_HEADER, CSV_BLANK_COLUMN) is never written."""
        with pytest.raises(ValueError, match="column"):
            format_csv(columns, [{}], spreadsheet_safe=False)

    @pytest.mark.parametrize("delimiter", ["", ",,", '"', "\r", "\n", "\x00"])
    def test_unusable_delimiters_are_refused(self, delimiter: str) -> None:
        """A delimiter that cannot round-trip is a ValueError in both directions."""
        with pytest.raises(ValueError, match="delimiter"):
            format_csv(("a",), [], spreadsheet_safe=False, delimiter=delimiter)
        with pytest.raises(ValueError, match="delimiter"):
            parse_csv(b"a\n", delimiter=delimiter)

    def test_output_that_would_read_as_a_byte_order_mark_is_refused(self) -> None:
        """Text whose encoded form starts like a BOM would lose or fail its first bytes."""
        with pytest.raises(ValueError, match="byte-order mark"):
            encode_csv(format_csv(("\ufeffid",), [], spreadsheet_safe=False), "utf-8")
        with pytest.raises(ValueError, match="byte-order mark"):
            encode_csv(format_csv(("ÿþid",), [], spreadsheet_safe=False), "latin-1")

    def test_column_names_get_the_value_checks(self) -> None:
        """A header that the reader would reject is refused when writing."""
        with pytest.raises(ValueError, match="NUL"):
            format_csv(("a\x00b",), [], spreadsheet_safe=False)
        with pytest.raises(ValueError, match="longer than"):
            format_csv(("x" * (MAX_FIELD_LENGTH + 1),), [], spreadsheet_safe=False)

    def test_bad_columns_and_values_are_errors(self) -> None:
        """Bad columns and values are errors."""
        with pytest.raises(ValueError, match="duplicate"):
            format_csv(("id", "id"), [], spreadsheet_safe=False)
        with pytest.raises(ValueError, match="NUL"):
            format_csv(("id",), [{"id": "a\x00b"}], spreadsheet_safe=False)
        with pytest.raises(ValueError, match="finite"):
            format_csv(("x",), [{"x": math.nan}], spreadsheet_safe=False)

    def test_decimal_and_date_values(self) -> None:
        """Decimal and date values."""
        text = format_csv(
            ("amount", "day"),
            [{"amount": Decimal("1234.50"), "day": date(2026, 3, 31)}],
            spreadsheet_safe=True,
        )
        assert text.splitlines()[1] == "1234.50,2026-03-31"
        with pytest.raises(ValueError, match="finite"):
            format_csv(("a",), [{"a": Decimal("NaN")}], spreadsheet_safe=False)
        with pytest.raises(ValueError, match="cannot write a list"):
            format_csv(("a",), [{"a": [1]}], spreadsheet_safe=False)

    def test_values_are_written_in_a_form_the_reader_types_back(self) -> None:
        """Values are written in a form the reader types back."""
        when = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone(timedelta(hours=-5)))
        text = format_csv(
            ("account_id", "ok", "n", "x", "as_of", "gone"),
            [{"account_id": "A1", "ok": True, "n": 3, "x": 0.1, "as_of": when, "gone": None}],
            spreadsheet_safe=False,
        )
        assert text.splitlines()[1] == "A1,true,3,0.1,2026-01-02T03:04:05-05:00,"


# --- Property-style round trips --------------------------------------------

_TEXT = st.text(
    alphabet=st.characters(blacklist_categories=["Cs"], blacklist_characters="\x00"),
    min_size=1,
    max_size=40,
)
_HOSTILE = st.one_of(
    _TEXT,
    st.sampled_from(["Acme, Inc.", '"', '""', "\n", "\r\n", "\r", "=1+1", "-2", "@x", "'x"]),
    st.builds(lambda a, b: a + b, st.sampled_from(["=", "+", "-", "@", "'", "\t", "\r"]), _TEXT),
)


@settings(max_examples=150, deadline=None)
@given(
    rows=st.lists(st.lists(_HOSTILE, min_size=3, max_size=3), max_size=8),
    spreadsheet_safe=st.booleans(),
    delimiter=st.sampled_from([",", ";", "\t", "|"]),
)
def test_text_round_trip(rows: list[list[str]], spreadsheet_safe: bool, delimiter: str) -> None:
    """Any text survives format_csv then parse_csv, in both modes."""
    columns = ("a", "b", "c")
    records = [dict(zip(columns, row, strict=True)) for row in rows]
    text = format_csv(columns, records, spreadsheet_safe=spreadsheet_safe, delimiter=delimiter)
    for encoding in ("utf-8", "utf-16"):
        table = parse_csv(
            text.encode(encoding),
            encoding=encoding,
            delimiter=delimiter,
            spreadsheet_safe=spreadsheet_safe,
        )
        assert table.header == columns
        assert table.records() == records


_TYPED_SCHEMA = FeatureSchema(
    schema_id="roundtrip.v1",
    features=(
        FeatureSpec(name="name", dtype="string", missing="keep"),
        FeatureSpec(name="arr", dtype="float", missing="keep"),
        FeatureSpec(name="seats", dtype="integer"),
        FeatureSpec(name="customer", dtype="boolean"),
        FeatureSpec(name="tier", dtype="categorical", allowed_values=("gold", "silver")),
    ),
    entity_key="account_id",
    event_time="as_of",
)


@st.composite
def _typed_rows(draw: st.DrawFn) -> list[dict[str, Any]]:
    """Rows of every dtype the writer and reader support."""
    count = draw(st.integers(min_value=0, max_value=6))
    return [
        {
            "account_id": f"A{i}",
            "as_of": draw(
                st.datetimes(
                    min_value=datetime(1990, 1, 1),
                    max_value=datetime(2090, 1, 1),
                    timezones=st.sampled_from([UTC, timezone(timedelta(hours=5, minutes=30))]),
                )
            ),
            "name": draw(st.one_of(st.none(), _HOSTILE)),
            "arr": draw(st.one_of(st.none(), st.floats(allow_nan=False, allow_infinity=False))),
            "seats": draw(st.integers(min_value=-(2**63), max_value=2**63)),
            "customer": draw(st.booleans()),
            "tier": draw(st.sampled_from(["gold", "silver"])),
        }
        for i in range(count)
    ]


@settings(max_examples=100, deadline=None)
@given(rows=_typed_rows(), spreadsheet_safe=st.booleans())
def test_typed_round_trip(rows: list[dict[str, Any]], spreadsheet_safe: bool) -> None:
    """Typed rows survive format_csv, parse_csv and validate_csv."""
    columns = ("account_id", "as_of", "name", "arr", "seats", "customer", "tier")
    text = format_csv(columns, rows, spreadsheet_safe=spreadsheet_safe)
    frame = validate_csv(parse_csv(text.encode(), spreadsheet_safe=spreadsheet_safe), _TYPED_SCHEMA)
    assert frame.entity_keys == tuple(r["account_id"] for r in rows)
    assert frame.event_times == tuple(r["as_of"] for r in rows)
    for got, want in zip(frame.rows(), rows, strict=True):
        expected: Mapping[str, Any] = {k: want[k] for k in got}
        assert got == expected


_ANY_TEXT = st.text(max_size=12)
_CELL = st.one_of(st.none(), _ANY_TEXT, st.sampled_from(["=1", "-2", "'x", "\r\n", ",", '"']))


@settings(max_examples=300, deadline=None)
@given(
    columns=st.lists(_ANY_TEXT, max_size=4),
    cells=st.lists(st.lists(_CELL, min_size=4, max_size=4), max_size=4),
    spreadsheet_safe=st.booleans(),
    delimiter=st.sampled_from([",", ";", "\t", "|", " ", "a", "'", "=", "\x00", '"', ""]),
    encoding=st.sampled_from(["utf-8", "utf-16", "cp1252", "latin-1"]),
)
def test_every_accepted_write_reads_back(
    columns: list[str],
    cells: list[list[str | None]],
    spreadsheet_safe: bool,
    delimiter: str,
    encoding: str,
) -> None:
    """Whatever format_csv and encode_csv accept, parse_csv and iter_csv read back exactly."""
    rows = [dict(zip(columns, row, strict=False)) for row in cells]
    try:
        text = format_csv(columns, rows, spreadsheet_safe=spreadsheet_safe, delimiter=delimiter)
        data = encode_csv(text, encoding, spreadsheet_safe=spreadsheet_safe)
    except ValueError:  # refused (UnicodeEncodeError is a ValueError too)
        return
    table = parse_csv(
        data, encoding=encoding, delimiter=delimiter, spreadsheet_safe=spreadsheet_safe
    )
    assert table.header == tuple(columns)
    expected = [{k: ("" if v is None else v) for k, v in row.items()} for row in rows]
    assert table.records() == expected
    streamed = iter_csv(
        io.BytesIO(data), encoding=encoding, delimiter=delimiter, spreadsheet_safe=spreadsheet_safe
    )
    assert list(streamed) == expected


@pytest.mark.parametrize("text", ["1e400", "-1e400", "1e-400", "-2.5e-330"])
def test_a_float_cell_that_overflows_or_underflows_is_refused(text: str) -> None:
    """``1e400`` must not read as ``inf``, nor a non-zero ``1e-400`` as ``0.0``."""
    from ml_contracts.csv_format import parse_cell
    from ml_contracts.errors import SafeValueError

    with pytest.raises(SafeValueError):
        parse_cell(FeatureSpec(name="x", dtype="float"), text)


@pytest.mark.parametrize(("text", "value"), [("0e-1000000", 0.0), ("-0.0", -0.0), ("1e308", 1e308)])
def test_a_float_cell_at_the_edge_of_the_range_reads_exactly(text: str, value: float) -> None:
    """Zero written with any exponent, and the largest finite magnitudes, still read."""
    from ml_contracts.csv_format import parse_cell

    assert parse_cell(FeatureSpec(name="x", dtype="float"), text) == value


def test_an_integer_cell_with_a_tiny_exponent_is_refused_not_rounded() -> None:
    """``1e-1000000`` is not a whole number; ``0e-1000000`` is exactly zero."""
    from ml_contracts.csv_format import parse_cell
    from ml_contracts.errors import SafeValueError

    spec = FeatureSpec(name="n", dtype="integer")
    with pytest.raises(SafeValueError):
        parse_cell(spec, "1e-1000000")
    assert parse_cell(spec, "0e-1000000") == 0


@pytest.mark.parametrize(
    "text",
    ["1e-9999999999999999999", "1e-999999999999999999999999999999999999", "5e-10000000"],
)
def test_a_float_with_an_extreme_exponent_is_an_error_not_a_crash(text: str) -> None:
    """Exponents past Decimal's range are refused like any underflow, never raised as-is."""
    from ml_contracts.csv_format import parse_cell
    from ml_contracts.errors import SafeValueError

    with pytest.raises(SafeValueError):
        parse_cell(FeatureSpec(name="x", dtype="float"), text)


def test_zero_with_an_extreme_exponent_is_still_zero() -> None:
    """``0e-9999999999999999999`` is exactly zero: no non-zero digit, nothing lost."""
    from ml_contracts.csv_format import parse_cell

    assert parse_cell(FeatureSpec(name="x", dtype="float"), "0.000e-9999999999999999999") == 0.0


@pytest.mark.parametrize(
    ("raw", "line", "offset"),
    [
        (b"\xef\xbb\xbfid\n\xff\n", 2, 6),
        (b"id\n\xff\n", 2, 3),
        (b"\xef\xbb\xbfid,x\nA,1\nB,\xff\n", 3, 14),
    ],
    ids=["bom-first-row", "no-bom", "bom-later-row"],
)
def test_a_decode_error_after_a_byte_order_mark_names_the_right_line_and_byte(
    raw: bytes, line: int, offset: int
) -> None:
    """The BOM's three bytes count toward the offset, and it does not shift the line."""
    with pytest.raises(CSVValidationError) as caught:
        parse_csv(raw)
    [issue] = caught.value.issues
    assert issue.code == "CSV_ENCODING" and issue.line == line
    assert f"offset {offset} " in issue.message


def test_a_declared_utf_8_sig_file_reports_the_same_positions() -> None:
    """``encoding='utf-8-sig'`` strips the same BOM and counts it the same way."""
    with pytest.raises(CSVValidationError) as caught:
        parse_csv(b"\xef\xbb\xbfid,x\nA,1\nB,\xff\n", encoding="utf-8-sig")
    [issue] = caught.value.issues
    assert issue.line == 3 and "offset 14 " in issue.message


@pytest.mark.parametrize("dtype", ["float", "integer"])
@pytest.mark.parametrize("text", ["٣", "١٢", "٣e-400", "５"])
def test_numbers_take_ascii_digits_only(dtype: FeatureDtype, text: str) -> None:
    """Arabic-Indic or full-width digits are refused, not read (``٣e-400`` would become 0)."""
    from ml_contracts.csv_format import parse_cell
    from ml_contracts.errors import SafeValueError

    with pytest.raises(SafeValueError):
        parse_cell(FeatureSpec(name="x", dtype=dtype), text)


class _Pieces(io.RawIOBase):
    """A byte stream that returns its data in the given pieces, one per read."""

    def __init__(self, *pieces: bytes) -> None:
        """Hold ``pieces`` to hand out one ``read`` at a time."""
        super().__init__()
        self._pieces = list(pieces)

    def readable(self) -> bool:
        """It is readable."""
        return True

    def read(self, size: int = -1) -> bytes:
        """The next piece, or ``b""`` at the end."""
        return self._pieces.pop(0) if self._pieces else b""


@pytest.mark.parametrize(
    "pieces",
    [
        (b"\xef\xbb\xbf", b"id,x\nA,1\n"),
        (b"\xef", b"\xbb\xbf", b"id,x\nA,1\n"),
        (b"\xef\xbb\xbfid,x\n", b"A,1\n"),
    ],
    ids=["bom-alone", "bom-split", "bom-with-header"],
)
def test_a_stream_whose_first_read_is_only_the_bom_still_reads(pieces: tuple[bytes, ...]) -> None:
    """Stripping a BOM that arrived alone must not end the stream (``CSV_NO_HEADER``)."""
    rows = list(iter_csv(_Pieces(*pieces)))
    assert [dict(r) for r in rows] == [{"id": "A", "x": "1"}]


@pytest.mark.parametrize(
    ("pieces", "named"),
    [
        ((b"\xff", b"\xfei\x00d\x00\n\x00"), "UTF-16"),
        ((b"\xff\xfe", b"\x00\x00i\x00\x00\x00"), "UTF-32"),
        ((b"\xfe", b"\xffi\x00"), "UTF-16"),
    ],
    ids=["utf16-le-split", "utf32-le-split", "utf16-be-split"],
)
def test_a_foreign_bom_split_across_short_reads_is_still_named(
    pieces: tuple[bytes, ...], named: str
) -> None:
    """At least four bytes are read before the BOM check, so a split BOM is recognised."""
    with pytest.raises(CSVValidationError) as caught:
        list(iter_csv(_Pieces(*pieces)))
    [issue] = caught.value.issues
    assert issue.code == "CSV_ENCODING" and f"{named} byte-order mark" in issue.message
