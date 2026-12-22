"""Operator recovery of one complete, stopped workspace at its original location."""

import hashlib
import os
import stat
from pathlib import Path

from ml_adapters.workflow_restore import check_scope
from ml_contracts.base import ContractBase, Digest, canonical_digest

from .model_io import _bytes, _directory, _exists, _identity, _write

_ORIGIN = ".workflow-origin"
_AUTHORITY = "ML_WORKFLOW_RESTORE_AUTHORITY"


class _Grant(ContractBase):
    """The operator keeps this approval outside the restored tree."""

    destination: str
    key: str
    backup: Digest
    root: tuple[int, int]
    ledger: tuple[int, int]
    data: tuple[int, int]


def _private(info: os.stat_result) -> None:
    """Require the local operator to own this entry and control all writes."""
    if info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise PermissionError("Choose an operator-controlled private location.")


def _pin(fd: int, name: str, *, directory: bool = False) -> tuple[int, int]:
    """Check type, access and link count before identifying a filesystem object."""
    info = os.stat(name, dir_fd=fd, follow_symlinks=False)
    # Symlink permission bits vary by platform. Reject invalid entries first.
    if not (
        stat.S_ISDIR(info.st_mode)
        if directory
        else stat.S_ISREG(info.st_mode) and info.st_nlink == 1
    ):
        raise ValueError("Expected ordinary private workspace files.")
    _private(info)
    return info.st_dev, info.st_ino


def _grant(workspace: Path, fd: int, key: str, backup: str) -> _Grant:
    """Bind one operator decision to the physical replacement and original key."""
    return _Grant(
        destination=str(workspace.absolute()),
        key=key,
        backup=backup,
        root=_identity(fd),
        ledger=_pin(fd, "workflow.sqlite"),
        data=_pin(fd, "workflow-data", directory=True),
    )


def _external(workspace: Path, path: Path) -> None:
    """Keep the operator approval independent of any files supplied by a backup."""
    if not path.is_absolute() or path.resolve().is_relative_to(workspace.resolve()):
        raise PermissionError("Keep restore authority outside the workspace.")


def _origin(workspace: Path, fd: int) -> bytes:
    """Mark the initial directory and location without embedding a logical grant."""
    return canonical_digest([str(workspace.absolute()), *_identity(fd)]).encode()


def workspace_key(workspace: Path, fd: int) -> str:
    """An in-tree marker can refuse a copy but cannot grant an original identity."""
    _private(os.fstat(fd))
    if selected := os.environ.get(_AUTHORITY):
        path = Path(selected)
        _external(workspace, path)
        with _directory(path.parent) as parent:
            _private(os.fstat(parent))
            _pin(parent, path.name)
            grant = _Grant.model_validate_json(_bytes(parent, path.name, 8192))
        if grant != _grant(workspace, fd, grant.key, grant.backup):
            raise PermissionError("Restore authority does not match this workspace.")
        return grant.key
    if _exists(fd, _ORIGIN) and _bytes(fd, _ORIGIN, 64) != _origin(workspace, fd):
        raise PermissionError("Workspace moved. Verify the stopped backup before use.")
    return "w-" + hashlib.sha256(str(_identity(fd)).encode()).hexdigest()


def prepare_origin(workspace: Path, fd: int) -> None:
    """Check pre-marker histories before writing any new files or staging a request."""
    key = workspace_key(workspace, fd)
    check_scope(workspace, key)
    if not os.environ.get(_AUTHORITY) and not _exists(fd, _ORIGIN):
        try:
            _write(fd, _ORIGIN, _origin(workspace, fd))
            os.fsync(fd)
        except FileExistsError:
            pass
    with _directory(workspace) as current:
        if _identity(current) != _identity(fd) or workspace_key(workspace, current) != key:
            raise PermissionError("Workspace replaced during preparation.")


def _tree(fd: int) -> str:
    """Measure all names and bytes without following links or loading any artifact."""
    before = os.fstat(fd)
    _private(before)
    entries = []
    for name in sorted(os.listdir(fd)):
        info = os.stat(name, dir_fd=fd, follow_symlinks=False)
        if stat.S_ISDIR(info.st_mode):
            child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            try:
                entries.append((name, "directory", _tree(child)))
            finally:
                os.close(child)
        else:
            _pin(fd, name)
            if name.endswith((".sqlite-wal", ".sqlite-shm", ".sqlite-journal")):
                raise ValueError("Quiesce and reconcile database journals first.")
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            with os.fdopen(os.open(name, flags, dir_fd=fd), "rb") as stream:
                if not os.path.samestat(info, os.fstat(stream.fileno())):
                    raise ValueError("Workspace changed during verification.")
                entries.append((name, "file", hashlib.file_digest(stream, "sha256").hexdigest()))
                if info.st_ctime_ns != os.fstat(stream.fileno()).st_ctime_ns:
                    raise ValueError("File changed during verification.")
    if before.st_ctime_ns != os.fstat(fd).st_ctime_ns:
        raise ValueError("Directory changed during verification.")
    return canonical_digest([list(item) for item in entries])


def _digest(workspace: Path, fd: int, key: str) -> str:
    """Bind the original logical identity, destination and stopped file inventory."""
    return canonical_digest(["stopped-workflow/1", str(workspace.absolute()), key, _tree(fd)])


def checkpoint(workspace: Path) -> tuple[str, str]:
    """With all writers stopped, retain this original key and digest independently."""
    with _directory(workspace) as fd:
        key = workspace_key(workspace, fd)
        digest = _digest(workspace, fd, key)
        check_scope(workspace, key, stopped=True)
        return key, digest


def authorize_restore(
    workspace: Path, *, expected_key: str, expected_digest: str, authority: Path
) -> None:
    """Verify an offline exact copy against a separate trusted checkpoint.

    Never derive the expectations from the replacement. Point restored processes'
    ML_WORKFLOW_RESTORE_AUTHORITY at the newly created private approval file.
    """
    _external(workspace, authority)
    with _directory(workspace) as fd:
        if _digest(workspace, fd, expected_key) != expected_digest:
            raise ValueError("Stopped backup, original identity or destination changed.")
        grant = _grant(workspace, fd, expected_key, expected_digest)
        check_scope(workspace, expected_key, stopped=True)
        with _directory(workspace) as current, _directory(authority.parent) as parent:
            _private(os.fstat(parent))
            if (
                grant != _grant(workspace, current, expected_key, expected_digest)
                or _digest(workspace, current, expected_key) != expected_digest
            ):
                raise ValueError("Workspace changed during authorization.")
            _write(parent, authority.name, grant.model_dump_json().encode())
            os.fsync(parent)
