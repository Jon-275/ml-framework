"""One error shape for every API, CLI and stage: code, message, field, request id."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Annotated, Any, Literal, get_args

from pydantic import Field, ValidationError
from pydantic_core.core_schema import ErrorType

from .base import Contract, NonEmpty, SafeValueError

__all__ = [
    "WITHHELD",
    "ErrorCode",
    "ErrorEnvelope",
    "SafeValueError",
    "exception_type",
    "withheld_error",
]

#: Said in place of an exception's message wherever a failure is logged or stored.
WITHHELD = "message withheld: it can quote data values"


def exception_type(error: BaseException) -> str:
    """The exception's type name, qualified by module unless it is built in; never its message.

    An exception's message can quote the input that caused it (a cell value,
    an email, a credential), so a failure written to a log or a database names
    only this.
    """
    kind = type(error)
    if kind.__module__ == "builtins":
        return kind.__qualname__
    return f"{kind.__module__}.{kind.__qualname__}"


def withheld_error(error: BaseException) -> str:
    """What a log or database records for ``error``: its type, and that its message is withheld."""
    return f"{exception_type(error)} ({WITHHELD})"


#: Pydantic's own error types, whose messages describe the expected value and
#: never the input. ``value_error`` and ``assertion_error`` carry messages
#: written by validators, so they are not trusted here.
_BUILTIN_TYPES: frozenset[str] = frozenset(get_args(ErrorType)) - {
    "value_error",
    "assertion_error",
}
GENERIC_MESSAGE = "invalid value"
#: Characters an error code cannot hold (custom types may contain ``.`` or ``:``).
_NOT_CODE = re.compile(r"[^A-Z0-9_]")

#: Upper snake case, as the CRM errors already use (``INVALID_MODE``, ``OUTCOME_UNKNOWN``).
ErrorCode = Annotated[str, Field(pattern=r"^[A-Z][A-Z0-9_]{0,63}$")]


def _location(loc: tuple[int | str, ...]) -> str | None:
    """A pydantic error location as a dotted path: ``("rows", 3, "name")`` -> ``rows[3].name``."""
    path = ""
    for part in loc:
        path += f"[{part}]" if isinstance(part, int) else (f".{part}" if path else str(part))
    return path or None


class ErrorEnvelope(Contract):
    """A machine-readable error.

    ``code`` is stable and meant for programs; ``message`` is for people and
    may change. ``field`` is the offending input as a dotted path
    (``rows[3].industry``) when one field is at fault. ``request_id``
    correlates the error with the request or run that raised it.
    """

    kind: Literal["error"] = "error"
    code: ErrorCode
    message: NonEmpty
    field: Annotated[str, Field(min_length=1, max_length=256)] | None = None
    request_id: Annotated[str, Field(min_length=1, max_length=128)] | None = None

    @staticmethod
    def safe_message(item: Mapping[str, Any]) -> str:
        """The message of one pydantic error item, if it cannot quote the input.

        Kept: pydantic's built-in error messages, and ``value_error`` messages
        raised as :class:`~ml_contracts.base.SafeValueError`. Anything else
        (a plain ``ValueError``, an assertion, a custom error type) becomes
        ``"invalid value"``.
        """
        kind = item.get("type", "")
        message = str(item.get("msg") or "")
        context = item.get("ctx") or {}
        if kind in _BUILTIN_TYPES or (
            kind == "value_error" and isinstance(context.get("error"), SafeValueError)
        ):
            return message or GENERIC_MESSAGE
        return GENERIC_MESSAGE

    @classmethod
    def from_validation_error(
        cls, error: ValidationError, request_id: str | None = None
    ) -> tuple[ErrorEnvelope, ...]:
        """One envelope per pydantic error that never quotes the rejected input.

        The input pydantic attaches is dropped. The message is kept only when it
        cannot quote the input (see :meth:`safe_message`): pydantic's built-in
        messages and :class:`~ml_contracts.base.SafeValueError` messages.
        Any other validator message becomes ``"invalid value"``, keeping the
        code and field. The ``ValidationError`` itself is unchanged, so local
        developer errors keep their detail. The code is ``INVALID_`` plus the
        pydantic error type in upper case (``INVALID_MISSING``,
        ``INVALID_FLOAT_TYPE``). Messages and paths are cut to the envelope's
        limits.
        """
        envelopes = []
        for item in error.errors(include_input=False, include_url=False):
            code = "INVALID_" + _NOT_CODE.sub("_", item["type"].upper())
            envelopes.append(
                cls(
                    code=code[:64],
                    message=cls.safe_message(item)[:2048],
                    field=(_location(tuple(item["loc"])) or "")[:256] or None,
                    request_id=request_id,
                )
            )
        return tuple(envelopes)
