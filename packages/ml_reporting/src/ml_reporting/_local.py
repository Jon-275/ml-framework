"""Create-only storage on a private, operator-controlled POSIX filesystem."""

import ctypes
import os
import stat
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from secrets import token_hex

_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


@contextmanager
def directory(path: Path) -> Iterator[int]:
    """Resolve components without following links, including after a directory replacement."""
    if ".." in path.parts:
        raise ValueError("invalid workspace")
    parts = path.absolute().parts[1:]
    if sys.platform == "darwin" and parts[:1] in (("tmp",), ("var",)):
        parts = ("private", *parts)
    fd = os.open("/", _DIRECTORY)
    try:
        for part in parts:
            child = os.open(part, _DIRECTORY, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


class Root:
    """Pin the workspace identity and require a current service grant at each use."""

    def __init__(self, path: Path, authorize: Callable[[], bool]) -> None:
        self._path = path.absolute()
        self._authorize = authorize
        self.check()
        with directory(self._path) as fd:
            self._pin = os.fstat(fd)

    def check(self) -> None:
        """Fail closed on an expired or incomplete grant."""
        if self._authorize() is not True:
            raise PermissionError("Access unavailable. Check the workspace grant.")

    @contextmanager
    def open(self) -> Iterator[int]:
        """Keep all reads and writes relative to the authorized descriptor."""
        self.check()
        with directory(self._path) as fd:
            status = os.fstat(fd)
            if (
                not os.path.samestat(status, self._pin)
                or status.st_uid != os.geteuid()
                or status.st_mode & 0o077
            ):
                raise ValueError("INTEGRITY_ERROR: check private directory")
            yield fd


def rename(fd: int, stage: str, name: str) -> None:
    """Atomically publish a file or directory without replacing any prior name."""
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        operation, flags = libc.renameatx_np, 4  # RENAME_EXCL
    elif sys.platform == "linux":
        operation, flags = libc.renameat2, 1  # RENAME_NOREPLACE
    else:
        raise OSError("filesystem requires atomic no-replace rename")
    if operation(fd, os.fsencode(stage), fd, os.fsencode(name), flags):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    os.fsync(fd)


def read(fd: int, name: str, limit: int | None = None) -> bytes:
    """Reject links, nonregular files, changing payloads and incorrect lengths."""
    try:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with os.fdopen(os.open(name, flags, dir_fd=fd), "rb") as source:
            before = os.fstat(source.fileno())
            if (
                not stat.S_ISREG(before.st_mode)
                or before.st_nlink != 1
                or before.st_mode & 0o077
                or before.st_uid != os.geteuid()
                or (limit is not None and before.st_size != limit)
            ):
                raise ValueError("INTEGRITY_ERROR")
            data = source.read(before.st_size)
            if (
                before.st_ctime_ns != os.fstat(source.fileno()).st_ctime_ns
                or len(data) != before.st_size
            ):
                raise ValueError("INTEGRITY_ERROR")
            return data
    except FileNotFoundError:
        raise ValueError("EVIDENCE_UNAVAILABLE") from None
    except OSError:
        raise ValueError("INTEGRITY_ERROR") from None


def create(fd: int, name: str, data: bytes) -> None:
    """Write only to a fresh private stage and verify the synchronized content."""
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW
    with os.fdopen(os.open(name, flags, 0o600, dir_fd=fd), "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    if read(fd, name, len(data)) != data:
        raise ValueError("INTEGRITY_ERROR")


def exists(fd: int, name: str) -> bool:
    """Only definite absence permits creating a new authoritative name."""
    try:
        os.stat(name, dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


def save(fd: int, name: str, data: bytes, check: Callable[[], None]) -> None:
    """Converge on exact byte identity and preserve every conflicting copy."""
    if not exists(fd, name):
        stage = ".pending-" + token_hex(16)
        create(fd, stage, data)
        check()
        try:
            rename(fd, stage, name)
        except FileExistsError:
            os.unlink(stage, dir_fd=fd)
    if read(fd, name, len(data)) != data:
        raise ValueError("CONFLICT: INTEGRITY_ERROR")
    os.fsync(fd)
