"""The shared CLI convention: exit codes, one ErrorEnvelope per error, usage errors included."""

from __future__ import annotations

import io
import json

import pytest
from ml_contracts.cli_convention import (
    CLIError,
    EnvelopeArgumentParser,
    ExitCode,
    emit,
    envelope_for,
)
from ml_contracts.errors import ErrorEnvelope
from pydantic import BaseModel, ValidationError


def test_exit_codes_are_the_documented_zero_to_five() -> None:
    """The six codes and their values are fixed: scripts depend on them."""
    assert {code.name: int(code) for code in ExitCode} == {
        "OK": 0,
        "RUN_FAILED": 1,
        "BLOCKED": 2,
        "INCOMPLETE": 3,
        "REJECTED": 4,
        "UNAVAILABLE": 5,
    }


def test_a_usage_error_is_one_envelope_and_exit_2(capsys: pytest.CaptureFixture[str]) -> None:
    """argparse's own errors (unknown option, missing argument) are envelopes too."""
    parser = EnvelopeArgumentParser(prog="tool")
    commands = parser.add_subparsers(dest="command", required=True)
    show = commands.add_parser("show", help="show it")
    show.add_argument("--id", required=True, help="the id")
    with pytest.raises(SystemExit) as exit_info:
        parser.parse_args(["show"])
    assert exit_info.value.code == ExitCode.BLOCKED
    captured = capsys.readouterr()
    assert captured.out == ""
    (line,) = captured.err.splitlines()
    envelope = ErrorEnvelope.model_validate_json(line)
    assert envelope.code == "USAGE_ERROR"
    assert "--id" in envelope.message and "tool show --help" in envelope.message


def test_cli_error_keeps_its_code_exit_code_and_field() -> None:
    """A CLIError is reported exactly as raised."""
    error = CLIError("MODEL_NOT_FOUND", "no model x", exit_code=ExitCode.BLOCKED, field="model-id")
    envelope, code = envelope_for(error)
    assert (envelope.code, envelope.field, code) == ("MODEL_NOT_FOUND", "model-id", 2)


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (ValueError("bad value"), "INVALID_INPUT"),
        (FileNotFoundError(2, "No such file", "x.json"), "IO_ERROR"),
        (RuntimeError("locked"), "OPERATION_BLOCKED"),
        (ModuleNotFoundError("No module named 'xgboost'", name="xgboost"), "MISSING_DEPENDENCY"),
    ],
)
def test_ordinary_errors_are_blocked_with_a_stable_code(error: Exception, code: str) -> None:
    """Input, file, state and dependency errors are exit 2 with a code scripts can test."""
    envelope, exit_code = envelope_for(error)
    assert envelope.code == code and exit_code == ExitCode.BLOCKED


def test_a_dependency_error_names_the_missing_package() -> None:
    """The message says what to install."""
    envelope, _ = envelope_for(ModuleNotFoundError("No module named 'xgboost'", name="xgboost"))
    assert "xgboost" in envelope.message


def test_a_defect_is_not_echoed() -> None:
    """An unexpected error's text may hold record values, so only its type is shown."""
    envelope, code = envelope_for(KeyError("acct-secret-name"))
    assert envelope.code == "INTERNAL_ERROR" and code == ExitCode.BLOCKED
    assert "acct-secret-name" not in envelope.message and "--verbose" in envelope.message


def test_a_validation_error_does_not_quote_the_input() -> None:
    """Pydantic errors are reported with their field, never the rejected value."""

    class Row(BaseModel):
        employees: int

    with pytest.raises(ValidationError) as caught:
        Row.model_validate({"employees": "secret-text"})
    envelope, code = envelope_for(caught.value)
    assert envelope.field == "employees" and code == ExitCode.BLOCKED
    assert "secret-text" not in envelope.model_dump_json()


def test_an_error_carrying_its_own_envelope_keeps_it() -> None:
    """Errors that already hold an ErrorEnvelope are reported with it."""

    class Wired(Exception):
        envelope = ErrorEnvelope(code="STAGE_WIRING", message="stage x needs y")

    envelope, code = envelope_for(Wired())
    assert envelope.code == "STAGE_WIRING" and code == ExitCode.BLOCKED


def test_emit_prints_one_json_line() -> None:
    """``emit`` writes one compact JSON object and a newline."""
    stream = io.StringIO()
    emit(CLIError("X_FAILED", "it failed").envelope, stream)
    (line,) = stream.getvalue().splitlines()
    shown = json.loads(line)
    assert (shown["kind"], shown["code"], shown["message"]) == ("error", "X_FAILED", "it failed")
    assert "field" not in shown and "request_id" not in shown


def test_codes_and_messages_are_cut_to_the_envelope_limits() -> None:
    """A long or odd code still makes a valid envelope."""
    envelope = CLIError("9 bad-code " * 20, "m" * 5000).envelope
    assert envelope.code.startswith("E_") and len(envelope.code) <= 64
    assert len(envelope.message) == 2048
