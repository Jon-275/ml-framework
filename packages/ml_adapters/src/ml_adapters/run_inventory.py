"""Read installed package identities without loading entry points or saving provenance URLs."""

import os
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from importlib import metadata
from typing import Annotated, Self

from ml_contracts import Contract
from ml_contracts.base import Digest, Identifier, PositiveInt
from pydantic import Field, model_validator

_LOCK = ContextVar[str | None]("reviewed_lock_sha256", default=None)
_Component = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,63}$")]
_Name = Annotated[str, Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")]
# Installed wheels normally carry a normalized version. Reject direct references and
# other non-version text instead of guessing which parts might be safe to retain.
_Version = Annotated[
    str,
    Field(
        pattern=r"^([0-9]+!)?[0-9]+(\.[0-9]+)*((a|b|rc)[0-9]+)?"
        r"(\.post[0-9]+)?(\.dev[0-9]+)?(\+[a-z0-9]+(\.[a-z0-9]+)*)?$"
    ),
]


class RuntimeInventory(Contract):
    """Environment observed by the successful process, independent of its cache key."""

    implementation: _Component
    python: _Version
    platform: _Component
    machine: _Component
    lock_sha256: Digest | None
    distributions: tuple[tuple[_Name, _Version], ...]

    @model_validator(mode="after")
    def ordered(self) -> Self:
        """Refuse an empty inventory or multiple records for one normalized name."""
        names = [name for name, _ in self.distributions]
        if not names or names != sorted(set(names)):
            raise ValueError("missing, duplicate or unordered distribution")
        return self


class AttemptInventory(Contract):
    """One original inventory bound to the successful training receipt."""

    run_id: Identifier
    attempt: PositiveInt
    binding: Digest
    result_digest: Digest
    inventory: RuntimeInventory


@contextmanager
def reviewed_lock(sha256: str) -> Iterator[None]:
    """Supply the digest of a lock independently verified for this installation."""
    if type(sha256) is not str or re.fullmatch("[a-f0-9]{64}", sha256) is None:
        raise ValueError("invalid reviewed lock digest")
    token = _LOCK.set(sha256)
    try:
        yield
    finally:
        _LOCK.reset(token)


def capture_inventory() -> RuntimeInventory:
    """Read only unambiguous Name and Version headers in a stable local environment."""
    try:
        packages: list[tuple[str, str]] = []
        for distribution in metadata.distributions():
            fields = distribution.metadata
            names = fields.get_all("Name", [])
            versions = fields.get_all("Version", [])
            if len(names) != 1 or len(versions) != 1 or not names[0].isascii():
                raise ValueError
            name = re.sub(r"[-_.]+", "-", names[0]).lower()
            packages.append((name, versions[0]))
        return RuntimeInventory(
            implementation=sys.implementation.name,
            python=".".join(map(str, sys.version_info[:3])),
            platform=sys.platform,
            machine=os.uname().machine,
            lock_sha256=_LOCK.get(),
            distributions=tuple(sorted(packages)),
        )
    except (AttributeError, OSError, TypeError, ValueError):
        raise ValueError("Cannot verify the installed inventory. Check package metadata.") from None
