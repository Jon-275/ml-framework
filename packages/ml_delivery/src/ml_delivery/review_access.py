"""Release cohort counts or separately approved inventory differences on a stopped copy."""

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from .run_evidence import InventoryReview, Receipt, inspect_inventory, inspect_run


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


@dataclass(frozen=True)
class InventoryGrant(Grant):
    """Separate inventory review permission with optional independent pins."""

    attempt_inventory_digest: str | None = field(default=None, kw_only=True)
    qualified_inventory_digest: str | None = field(default=None, kw_only=True)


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
    )


def _authorize(grant: Grant, request: Request, now: datetime, actions: tuple[str, ...]) -> Path:
    """Check the grant and action before opening the copy or inspecting this environment."""
    if not (
        type(grant) in (Grant, InventoryGrant)
        and _valid(request)
        and _valid(grant.allowed)
        and grant.allowed == request
        and request.action in actions
        and all(
            type(t) is datetime and t.utcoffset() == timedelta()
            for t in (now, grant.expires, grant.retain_until)
        )
        and now < min(grant.expires, grant.retain_until)
    ):
        raise PermissionError("Access denied. Check the reader, purpose, receipt and deadlines.")
    if type(grant) is InventoryGrant:
        if request.action != "inventory":
            raise PermissionError("An inventory grant is limited to inventory review.")
        for digest in (grant.attempt_inventory_digest, grant.qualified_inventory_digest):
            if digest is not None and (
                type(digest) is not str or not re.fullmatch("[0-9a-f]{64}", digest)
            ):
                raise PermissionError("Access denied. Check the independent inventory digests.")
    root = request.root
    try:
        if root.resolve(strict=True) != root or (root / "control.sqlite").lstat().st_nlink != 1:
            raise ValueError
    except (OSError, RuntimeError, ValueError):
        raise ValueError("Evidence withheld. Check the private copy.") from None
    return root


def review(grant: Grant, request: Request, now: datetime) -> dict[str, int]:
    """Use trusted UTC time and a current grant. Never deserialize a saved estimator.

    The operator authenticates the reader and keeps this copy private and quiescent.
    Withdrawing the grant stops new reviews without changing retained evidence.
    """
    root = _authorize(grant, request, now, ("inspect", "export"))
    try:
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


def review_inventory(grant: Grant, request: Request, now: datetime) -> InventoryReview:
    """Disclose dependency changes only for an independent, current inventory grant."""
    if type(grant) is not InventoryGrant:
        raise PermissionError("An inventory grant is required.")
    root = _authorize(grant, request, now, ("inventory",))
    return inspect_inventory(
        root,
        request.pin,
        attempt_inventory_digest=grant.attempt_inventory_digest,
        qualified_inventory_digest=grant.qualified_inventory_digest,
    )
