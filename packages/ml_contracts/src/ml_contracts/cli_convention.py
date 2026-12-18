"""The command-line convention every platform CLI follows: exit codes and one error shape.

- **Flag order:** ``PROG [global options] COMMAND [SUBCOMMAND] [options]``.
- **Errors:** one JSON :class:`~ml_contracts.errors.ErrorEnvelope` line on
  stderr (``kind``, ``code``, ``message``, ``field``, ``request_id``), usage
  errors included. ``code`` is stable and meant for scripts; ``message`` is for
  people and may change. Standard output carries only the command's result.
- **Exit codes:** :class:`ExitCode`, 0 to 5, with the same meaning in every CLI.

``gtm`` (``gtm_delivery.errors``), ``gtm-models`` and ``ml-delivery`` share
these values; a test keeps them equal.
"""

from __future__ import annotations

import argparse
import re
import sys
from enum import IntEnum
from typing import NoReturn, TextIO

from pydantic import ValidationError

from .errors import ErrorEnvelope

__all__ = [
    "CLIError",
    "EnvelopeArgumentParser",
    "ExitCode",
    "emit",
    "envelope_for",
    "make_envelope",
]

_NOT_CODE = re.compile(r"[^A-Z0-9_]")


class ExitCode(IntEnum):
    """Process exit codes shared by every platform CLI (documented in the CLI reference)."""

    #: The command did what was asked.
    OK = 0
    #: The command ran and its result is a failure: a stage failed, a model is
    #: unhealthy, or CRM writes did not succeed. The result is on stdout.
    RUN_FAILED = 1
    #: Nothing was done: bad usage, invalid input or settings, missing
    #: credentials, an unknown id, or saved state that cannot be trusted.
    BLOCKED = 2
    #: The evidence is incomplete: outcomes not matured, an inconclusive
    #: comparison, or a saved run with stages still to run.
    INCOMPLETE = 3
    #: A policy comparison rejected the candidate.
    REJECTED = 4
    #: An external system (the CRM) refused or could not be reached.
    UNAVAILABLE = 5


def make_envelope(
    code: str, message: str, field: str | None = None, request_id: str | None = None
) -> ErrorEnvelope:
    """An envelope with ``code`` made upper snake case and every value cut to the limits."""
    clean = _NOT_CODE.sub("_", code.upper()).strip("_") or "ERROR"
    if not clean[0].isalpha():
        clean = "E_" + clean
    return ErrorEnvelope(
        code=clean[:64],
        message=(message.strip() or "error")[:2048],
        field=field[:256] if field else None,
        request_id=request_id[:128] if request_id else None,
    )


class CLIError(Exception):
    """An error a CLI reports as one envelope with a chosen exit code."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        exit_code: ExitCode = ExitCode.BLOCKED,
        field: str | None = None,
        request_id: str | None = None,
    ) -> None:
        """Create the error; ``code`` is upper snake case (``MODEL_NOT_FOUND``)."""
        super().__init__(message)
        self.code = code
        self.message = message
        self.exit_code = exit_code
        self.field = field
        self.request_id = request_id

    @property
    def envelope(self) -> ErrorEnvelope:
        """The error as an :class:`ErrorEnvelope`."""
        return make_envelope(self.code, self.message, self.field, self.request_id)


def envelope_for(error: BaseException) -> tuple[ErrorEnvelope, ExitCode]:
    """The envelope and exit code for ``error``.

    A :class:`CLIError` and any error carrying its own ``envelope`` keep it.
    A pydantic validation error is reported without quoting the rejected input.
    Missing optional dependencies, file errors, invalid values and refused
    operations get stable codes and exit 2. Anything else is a defect: its text
    may hold record values, so only its type is shown.
    """
    if isinstance(error, CLIError):
        return error.envelope, error.exit_code
    own = getattr(error, "envelope", None)
    if isinstance(own, ErrorEnvelope):
        return own, ExitCode.BLOCKED
    if isinstance(error, ValidationError):
        found = ErrorEnvelope.from_validation_error(error)
        if found:
            return found[0], ExitCode.BLOCKED
        return make_envelope("INVALID_INPUT", "invalid input"), ExitCode.BLOCKED
    if isinstance(error, ImportError):
        missing = error.name or "an optional dependency"
        return (
            make_envelope(
                "MISSING_DEPENDENCY",
                f"this command needs {missing}, which is not installed; "
                "reinstall the environment (`uv sync --locked`)",
            ),
            ExitCode.BLOCKED,
        )
    if isinstance(error, OSError):
        return make_envelope("IO_ERROR", str(error) or type(error).__name__), ExitCode.BLOCKED
    if isinstance(error, ValueError):
        return make_envelope("INVALID_INPUT", str(error) or "invalid input"), ExitCode.BLOCKED
    if isinstance(error, RuntimeError):
        return (
            make_envelope("OPERATION_BLOCKED", str(error) or type(error).__name__),
            ExitCode.BLOCKED,
        )
    return (
        make_envelope(
            "INTERNAL_ERROR",
            f"unexpected {type(error).__name__}; run again with --verbose for the traceback",
        ),
        ExitCode.BLOCKED,
    )


def emit(envelope: ErrorEnvelope, stream: TextIO | None = None) -> None:
    """Print ``envelope`` as one JSON line to ``stream`` (stderr by default)."""
    print(envelope.model_dump_json(exclude_none=True), file=stream or sys.stderr)


class EnvelopeArgumentParser(argparse.ArgumentParser):
    """An argument parser whose usage errors are one ErrorEnvelope and exit code 2.

    Subcommand parsers made with ``add_subparsers().add_parser`` are of the
    same class, so every level reports usage errors the same way.
    """

    def error(self, message: str) -> NoReturn:
        """Report a usage error as an envelope and exit with :attr:`ExitCode.BLOCKED`."""
        emit(make_envelope("USAGE_ERROR", f"{self.prog}: {message}; see `{self.prog} --help`"))
        raise SystemExit(ExitCode.BLOCKED)
