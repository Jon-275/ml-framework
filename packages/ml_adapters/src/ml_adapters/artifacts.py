"""Content-addressed files for locally produced, trusted sklearn artifacts."""

from __future__ import annotations

import hashlib
import io
import os
import re
import stat
import tempfile
from pathlib import Path
from typing import cast

from ml_framework.algorithms import Classifier


class ArtifactStore:
    def __init__(self, root: Path):
        """Use only a private directory controlled by the operator."""
        if os.name != "posix" or not all(
            hasattr(os, flag) for flag in ("O_NOFOLLOW", "O_NONBLOCK", "link")
        ):
            raise RuntimeError("Artifact storage requires POSIX file flags and hard links.")
        if root.is_symlink():
            raise ValueError("linked artifact directory")
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def _path(self, digest: str) -> Path:
        """Resolve a digest within the trusted directory."""
        if self.root.is_symlink():
            raise ValueError("linked artifact directory")
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError("invalid artifact digest")
        return self.root / f"{digest}.joblib"

    def save(self, model: Classifier) -> str:
        """Publish a classifier by content."""
        return self.save_object(model)

    def save_object(self, model: object) -> str:
        """Publish complete bytes or compare against an existing private file."""
        import joblib

        stream = io.BytesIO()
        joblib.dump(model, stream, compress=3)
        payload = stream.getvalue()
        digest = hashlib.sha256(payload).hexdigest()
        path = self._path(digest)
        handle, temporary_name = tempfile.mkstemp(prefix=".artifact-", dir=self.root)
        temporary = Path(temporary_name)
        try:
            with os.fdopen(handle, "wb") as output:
                output.write(payload)
                output.flush()
                os.fsync(output.fileno())
            try:
                os.link(temporary, path)
            except FileExistsError:
                if self._read(path) != payload:
                    raise ValueError("artifact content-address collision or corruption") from None
        finally:
            temporary.unlink(missing_ok=True)
        return digest

    @staticmethod
    def _read(path: Path) -> bytes:
        """Reject aliases and special files, including on a duplicate publication."""
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("expected a private regular artifact")
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
            opened = os.fstat(stream.fileno())
            if not os.path.samestat(info, opened) or opened.st_nlink != 1:
                raise ValueError("artifact changed during verification")
            return stream.read()

    def verify(self, digest: str) -> bytes:
        """Check the content address before returning bytes."""
        payload = self._read(self._path(digest))
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError("artifact bytes do not match expected digest")
        return payload

    def load_trusted(self, digest: str) -> Classifier:
        """Only for this workspace's own artifacts, not arbitrary user-supplied files.

        Hash verification detects changes, not hostile pickle contents or authenticity.
        """

        return cast(Classifier, self.load_object_trusted(digest))

    def load_object_trusted(self, digest: str) -> object:
        """Deserialize only an approved local producer’s file."""
        import joblib

        payload = self.verify(digest)
        return cast(object, joblib.load(io.BytesIO(payload)))
