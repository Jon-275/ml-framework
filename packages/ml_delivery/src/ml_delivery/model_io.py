"""Local descriptor-based draft access in an approved single-operator directory."""

from __future__ import annotations

import fcntl
import json
import os
import re
import secrets
import stat
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

from ml_contracts.base import ContractBase
from ml_contracts.development import Selection
from ml_contracts.scoring import ScoredBatch
from ml_contracts.workflow import DraftReceipt
from ml_reporting import ModelIO
from pydantic import Field

from .workflow_spec import MAX_BYTES, resolve


class DraftAccess(ValueError):
    """A requested local file or its approved directory is unavailable."""


class DraftConflict(ValueError):
    """An existing destination or durable request conflicts with this write."""


@contextmanager
def _directory(path: Path) -> Iterator[int]:
    """Open one directory at a time without traversing user-controlled links."""
    if ".." in path.parts:
        raise DraftAccess("choose an approved project directory")
    absolute = path.absolute()
    parts = absolute.parts[1:]
    if sys.platform == "darwin" and parts[:1] in (("tmp",), ("var",)):
        parts = ("private", *parts)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", flags)
    try:
        for part in parts:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _identity(fd: int) -> tuple[int, int]:
    """Capture the filesystem and object number under the open descriptor."""
    info = os.fstat(fd)
    return info.st_dev, info.st_ino


def _bytes(fd: int, name: str, limit: int, *, owner: tuple[int, int] | None = None) -> bytes:
    """Check type and length before reading. Never block on a special file."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(name, flags, dir_fd=fd), "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
            raise DraftAccess("use a regular file within the authorized size")
        if owner is None and before.st_nlink != 1:
            raise DraftAccess("refuse linked inputs")
        if owner is not None and _identity(stream.fileno()) != owner:
            raise DraftConflict("draft identity changed")
        content = stream.read(limit + 1)
        after = os.fstat(stream.fileno())
        if len(content) != before.st_size or after.st_ctime_ns != before.st_ctime_ns:
            raise DraftAccess("file changed during read")
        return content


def _write(fd: int, name: str, content: bytes) -> tuple[int, int]:
    """Create and synchronize a private file without replacing any existing name."""
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW
    with os.fdopen(os.open(name, flags, 0o600, dir_fd=fd), "wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
        return _identity(stream.fileno())


def _exists(fd: int, name: str) -> bool:
    """Count inaccessible or dangling entries as occupied."""
    try:
        os.stat(name, dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


class _Claim(ContractBase):
    """A prepared draft binds replay to the inode named by the original writer."""

    receipt: DraftReceipt
    owner: tuple[int, int]
    nonce: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]


def _publish(fd: int, receipt: DraftReceipt, content: bytes) -> DraftReceipt:
    """Serialize local writers, sync the identity first and recover only its own bytes."""
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stem = ".workflow-" + sha256(receipt.request_id.encode()).hexdigest()
    ledger = stem + ".claim"
    if not _exists(fd, ledger):
        if _exists(fd, receipt.alias):
            raise DraftConflict("choose an unused draft name")
        # A crash before commitment leaves only private, unreferenced files.
        # Never adopt or unlink an unclaimed file on a later request.
        nonce = secrets.token_hex(16)
        stage = stem + "-" + nonce
        owner = _write(fd, stage + ".pending", content)
        claim = _Claim(receipt=receipt, owner=owner, nonce=nonce)
        prepared = stage + ".claim"
        _write(fd, prepared, claim.model_dump_json().encode())
        os.fsync(fd)
        os.link(prepared, ledger, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
    link = os.stat(ledger, dir_fd=fd, follow_symlinks=False)
    identity = (link.st_dev, link.st_ino)
    saved = _Claim.model_validate_json(_bytes(fd, ledger, 4096, owner=identity))
    stage = stem + "-" + saved.nonce
    staged = stage + ".pending"
    prepared = stage + ".claim"
    if link.st_nlink != 1:
        if (
            link.st_nlink != 2
            or _bytes(fd, prepared, 4096, owner=identity) != saved.model_dump_json().encode()
        ):
            raise DraftConflict("unexpected claim links")
        os.unlink(prepared, dir_fd=fd)
    os.fsync(fd)
    if saved.receipt != receipt:
        raise DraftConflict("request already binds a different draft")
    if not _exists(fd, receipt.alias):
        if _bytes(fd, staged, MAX_BYTES, owner=saved.owner) != content:
            raise DraftConflict("prepared bytes changed")
        os.link(staged, receipt.alias, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
        os.fsync(fd)
    if _bytes(fd, receipt.alias, MAX_BYTES, owner=saved.owner) != content:
        raise DraftConflict("draft bytes changed")
    if _exists(fd, staged):
        if _bytes(fd, staged, MAX_BYTES, owner=saved.owner) != content:
            raise DraftConflict("staged draft changed")
        os.unlink(staged, dir_fd=fd)
    os.fsync(fd)
    return saved.receipt


@dataclass(frozen=True)
class DraftPorts:
    """Minimal set of granted file names. A missing grant always denies access."""

    root: Path
    identity: tuple[int, int]
    config: str | None
    data: str | None
    output: str | None
    data_limit: int

    @contextmanager
    def _open(self) -> Iterator[int]:
        """Reject root substitution between validation and use."""
        try:
            with _directory(self.root) as fd:
                if _identity(fd) != self.identity:
                    raise DraftAccess("approved input directory changed")
                yield fd
                return
        except OSError:
            pass
        raise DraftAccess("check local file permissions and request state")

    def read(self, alias: str, scope: Literal["config", "data"]) -> bytes:
        """Return only explicitly named settings or source bytes under their own cap."""
        if scope == "config" and alias == self.config:
            limit = MAX_BYTES
        elif scope == "data" and alias == self.data:
            limit = self.data_limit
        else:
            raise DraftAccess("file outside authorized scope")
        with self._open() as fd:
            return _bytes(fd, alias, limit)

    def create(self, alias: str, canonical_bytes: bytes, request_id: str) -> DraftReceipt:
        """Commit only a resolved workflow. A request ID is scoped to this root."""
        if (
            alias != self.output
            or resolve(canonical_bytes, kind="json").canonical != canonical_bytes
        ):
            raise ValueError("select the authorized destination and a canonical draft")
        receipt = DraftReceipt(
            alias=alias, request_id=request_id, content=sha256(canonical_bytes).hexdigest()
        )
        with self._open() as fd:
            return _publish(fd, receipt, canonical_bytes)


def draft_ports(
    root: Path,
    *,
    config: str | None = None,
    data: str | None = None,
    output: str | None = None,
    data_limit: int = 0,
) -> DraftPorts:
    """Bind each grant to a single leaf under an existing local project directory."""
    for alias, suffix in ((config, "yaml|json"), (data, "csv"), (output, "yaml|json")):
        if alias is not None and not re.fullmatch(
            r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,95}\.(" + suffix + ")", alias
        ):
            raise ValueError("choose a simple local filename")
    if data is not None and not 0 < data_limit < sys.maxsize:
        raise ValueError("declare a data read budget")
    try:
        with _directory(root) as fd:
            return DraftPorts(root.absolute(), _identity(fd), config, data, output, data_limit)
    except OSError:
        pass
    raise DraftAccess("choose an existing approved directory without symbolic links")


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject ambiguous prediction rows before checking both methods."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate field")
    return result


def _check_panel(data: bytes, expected_counts: dict[str, int]) -> None:
    """Ensure every retained key carries both scores and only validation carries outcomes."""
    try:
        panel = json.loads(data, object_pairs_hook=_unique)
        if "score" in expected_counts and "input_shift" in panel:
            from ml_contracts.scoring import batch_counts
            from ml_framework.monitoring import Signals

            if batch_counts(Signals.model_validate_json(data).rows) != expected_counts:
                raise ValueError
            return
        if "score" in expected_counts:
            batch = ScoredBatch.model_validate_json(data)
            if batch.counts != expected_counts:
                raise ValueError
            return
        if "calibration" in panel:
            from ml_framework.promotion_evidence import check_calibrated_panel

            check_calibrated_panel(data)
            panel.pop("calibration")
            for row in panel["rows"]:
                row.pop("raw")
        if "selection" in panel:
            Selection.model_validate_json(json.dumps(panel.pop("selection"))).verify()
        counts = panel["counts"]
        rows = panel["rows"]
        if (
            set(panel) != {"rows", "counts"}
            or counts != expected_counts
            or set(counts)
            != {"train", "validation", "audit", "purged"}
            | ({"calibration"} if "calibration" in expected_counts else set())
            or any(type(n) is not int or n < 0 for n in counts.values())
            or not isinstance(rows, list)
        ):
            raise ValueError
        seen: set[str] = set()
        actual = {"train": 0, "validation": 0, "audit": 0}
        if "calibration" in expected_counts:
            actual["calibration"] = 0
        for row in rows:
            if (
                not isinstance(row, dict)
                or set(row) != {"key", "unit", "partition", "label", "candidate", "baseline"}
                or any(type(row[k]) is not str or not row[k].strip() for k in ("key", "unit"))
                or row["key"] in seen
                or any(
                    type(row[k]) not in (int, float) or not 0 <= row[k] <= 1
                    for k in ("baseline", "candidate")
                )
            ):
                raise ValueError
            label = row["label"]
            if row["partition"] == "validation":
                if type(label) is not int or label not in (0, 1):
                    raise ValueError
            elif label is not None:
                raise ValueError
            actual[row["partition"]] += 1
            seen.add(row["key"])
        if all(actual[k] == counts[k] for k in actual):
            return
    except (RecursionError, KeyError, ValueError, TypeError):
        raise ValueError("INTEGRITY_ERROR: invalid prediction panel") from None
    raise ValueError("INTEGRITY_ERROR: unmatched prediction panel")


def bind_ports(
    root: Path,
    *,
    authorize: Callable[[], bool],
    trusted_bundle: str | None = None,
    min_cell: int = 5,
) -> ModelIO:
    """Bind a private workflow root and any service-verified reload pin to this execution."""
    return ModelIO(root, authorize, _check_panel, trusted_bundle, min_cell)
