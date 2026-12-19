"""Release only cohort counts from an operator-approved, stopped private copy."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from .run_evidence import Receipt, inspect_run


@dataclass(frozen=True)
class Request:
    """The exact copy, reader, purpose, action and independently retained receipt."""

    root: Path
    reader: str
    purpose: str
    action: str
    pin: Receipt


@dataclass(frozen=True)
class Grant:
    """Current decision supplied independently by the trusted local operator."""

    allowed: Request
    expires: datetime
    retain_until: datetime


def _valid(request: Request) -> bool:
    """Reject ambiguous identities before comparing the two records."""
    return (
        type(request) is Request
        and isinstance(request.root, Path)
        and request.root.is_absolute()
        and type(request.pin) is Receipt
        and type(request.pin.attempt) is int
        and request.pin.attempt > 0
        and all(
            type(s) is str and s and s == s.strip()
            for s in (
                request.reader,
                request.purpose,
                request.action,
                request.pin.run_id,
                request.pin.binding,
                request.pin.digest,
            )
        )
        and request.action in ("inspect", "export")
    )


def review(grant: Grant, request: Request, now: datetime) -> dict[str, int]:
    """Use trusted UTC time and a current grant. Never deserialize a saved estimator.

    The operator authenticates the reader and keeps this copy private and quiescent.
    Withdrawing the grant stops new reviews without changing retained evidence.
    """
    if not (
        type(grant) is Grant
        and _valid(request)
        and _valid(grant.allowed)
        and grant.allowed == request
        and all(
            type(t) is datetime and t.utcoffset() == timedelta()
            for t in (now, grant.expires, grant.retain_until)
        )
        and now < min(grant.expires, grant.retain_until)
    ):
        raise PermissionError("Access denied. Check the reader, purpose, receipt and deadlines.")
    root = request.root
    try:
        if root.resolve(strict=True) != root or (root / "control.sqlite").lstat().st_nlink != 1:
            raise ValueError
        result = inspect_run(root, request.pin)
    except (OSError, RuntimeError, ValueError):
        raise ValueError(
            "Evidence withheld. Preserve the copy and restore a complete backup."
        ) from None
    return dict(
        training=result.training_rows,
        validation=result.validation_rows,
        reserved=result.audit_rows_reserved,
    )
