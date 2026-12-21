"""One local presentation ledger shared by full and reporting-only installations."""

import fcntl
import json
import os
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from secrets import token_hex

from . import _local

_VERSION = "report/1"
_AUDIENCE = "internal"
_POLICY = "approved-aggregate/1"


def _encoded(value: object) -> bytes:
    """Encode public metadata deterministically across processes."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


@dataclass(frozen=True)
class PresentationReceipt:
    """Completion record for both formats of one authorized presentation."""

    report_id: str
    manifest_digest: str
    locators: tuple[str, ...]
    analysis_id: str
    run_id: str


def report_id(digest: str, min_cell: int = 5) -> str:
    """Identify a single view before rendering, independently of the request key."""
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("invalid analysis digest")
    return (
        "report-" + sha256(_encoded([digest, _VERSION, _AUDIENCE, _POLICY, min_cell])).hexdigest()
    )


@dataclass(frozen=True)
class Presentation:
    """The two approved formats together with their independently pinned analysis."""

    run_id: str
    analysis_id: str
    digest: str
    json: bytes
    markdown: bytes
    min_cell: int = 5

    @property
    def files(self) -> dict[str, bytes]:
        """Keep authorized paths fixed and independent of display strings."""
        return {"report.json": self.json, "report.md": self.markdown}

    def manifest(self) -> bytes:
        """Bind the analysis, renderer and payload digests without a self-reference."""
        return _encoded(
            dict(
                run_id=self.run_id,
                analysis_id=self.analysis_id,
                analysis_digest=self.digest,
                report_id=report_id(self.digest, self.min_cell),
                renderer=_VERSION,
                audience=_AUDIENCE,
                policy=_POLICY,
                min_cell=self.min_cell,
                entries=[
                    dict(path=name, size=len(data), sha256=sha256(data).hexdigest())
                    for name, data in self.files.items()
                ],
            )
        )

    def receipt(self) -> PresentationReceipt:
        """Compute the expected receipt for comparison with the detached completion."""
        name = report_id(self.digest, self.min_cell)
        return PresentationReceipt(
            name,
            sha256(self.manifest()).hexdigest(),
            tuple(name + "/" + filename for filename in self.files),
            self.analysis_id,
            self.run_id,
        )


class PresentationLedger:
    """Stage, verify and seal each report under one cross-process workspace lock."""

    def __init__(self, root: Path, authorize: Callable[[], bool], *, nested: bool = False) -> None:
        self._root = _local.Root(root, authorize)
        self._nested = nested

    @contextmanager
    def _open(self, *, create: bool = False) -> Iterator[int]:
        """Give delivery and a separately mapped output root the same directory lock."""
        with self._root.open() as parent:
            if not self._nested:
                yield parent
                return
            if create and not _local.exists(parent, "presentations"):
                try:
                    os.mkdir("presentations", mode=0o700, dir_fd=parent)
                except FileExistsError:
                    pass
                os.fsync(parent)
            child = os.open(
                "presentations", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent
            )
            try:
                status = os.fstat(child)
                if status.st_uid != os.geteuid() or status.st_mode & 0o077:
                    raise ValueError("INTEGRITY_ERROR")
                yield child
            finally:
                os.close(child)

    def _complete(self, fd: int, document: Presentation) -> None:
        """Create the detached seal only after full inventory verification."""
        receipt = document.receipt()
        _local.save(fd, receipt.report_id + ".complete", _encoded(vars(receipt)), self._root.check)

    @staticmethod
    def _key(request_id: str) -> str:
        """Scope the presentation namespace independently of execution requests."""
        if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,95}", request_id):
            raise ValueError("invalid presentation request")
        return ".presentation-" + sha256(request_id.encode()).hexdigest()

    def lookup(self, request_id: str) -> tuple[str, str] | None:
        """Return a request pointer, requiring independent verification before display."""
        key = self._key(request_id)
        with self._root.open() as parent:
            if self._nested and not _local.exists(parent, "presentations"):
                return None
        with self._open() as fd:
            if not _local.exists(fd, key):
                return None
            raw = _local.read(fd, key)
            body, _, check = raw.rpartition(b":")
            match = re.fullmatch(
                rb"([A-Za-z0-9][A-Za-z0-9_-]{0,95}):(report-[0-9a-f]{64}):[0-9a-f]{64}", body
            )
            if not match or check != sha256(key.encode() + body).hexdigest().encode():
                raise ValueError("INTEGRITY_ERROR")
            self._root.check()
            return match[1].decode(), match[2].decode()

    def publish(self, document: Presentation, request_id: str) -> PresentationReceipt:
        """Reconcile interrupted publication only when every expected byte agrees."""
        key = self._key(request_id)
        if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,95}", document.run_id):
            raise ValueError("invalid run")
        name = report_id(document.digest, document.min_cell)
        with self._open(create=True) as fd:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # A prior presentation constrains every later view of this exact analysis.
            _local.save(
                fd,
                ".policy-" + document.digest,
                sha256(_encoded([_AUDIENCE, _POLICY, document.min_cell])).hexdigest().encode(),
                self._root.check,
            )
            binding = (
                document.run_id + ":" + name + ":" + document.receipt().manifest_digest
            ).encode()
            raw = binding + b":" + sha256(key.encode() + binding).hexdigest().encode()
            if _local.exists(fd, key) and _local.read(fd, key) != raw:
                raise ValueError("CONFLICT")
            _local.save(fd, key, raw, self._root.check)
            if not _local.exists(fd, name):
                if _local.exists(fd, name + ".complete"):
                    raise ValueError("INTEGRITY_ERROR")
                stage = ".report-" + token_hex(16)
                os.mkdir(stage, mode=0o700, dir_fd=fd)
                child = os.open(stage, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                try:
                    for filename, data in document.files.items():
                        _local.create(child, filename, data)
                    _local.create(child, "manifest.json", document.manifest())
                    os.fsync(child)
                finally:
                    os.close(child)
                self._root.check()
                _local.rename(fd, stage, name)
            self._check_files(fd, document)
            self._root.check()
            self._complete(fd, document)
            return self.verify(document)

    def _check_files(self, fd: int, document: Presentation) -> None:
        """Require complete, private regular files and the exact expected manifest."""
        files = {**document.files, "manifest.json": document.manifest()}
        try:
            child = os.open(
                report_id(document.digest, document.min_cell),
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=fd,
            )
            try:
                mode = os.fstat(child)
                if (
                    mode.st_mode & 0o077
                    or mode.st_uid != os.geteuid()
                    or set(os.listdir(child)) != files.keys()
                    or any(_local.read(child, k, len(v)) != v for k, v in files.items())
                ):
                    raise ValueError("INTEGRITY_ERROR")
            finally:
                os.close(child)
        except OSError:
            raise ValueError("INTEGRITY_ERROR") from None

    def verify(self, document: Presentation) -> PresentationReceipt:
        """A directory or manifest without an exact detached seal cannot certify success."""
        receipt = document.receipt()
        seal = _encoded(vars(receipt))
        with self._open() as fd:
            if _local.read(fd, receipt.report_id + ".complete", len(seal)) != seal:
                raise ValueError("INTEGRITY_ERROR")
            self._check_files(fd, document)
            self._root.check()
            if self._nested:
                return replace(
                    receipt, locators=tuple("presentations/" + loc for loc in receipt.locators)
                )
            return receipt
