"""Content-addressed files for locally produced, trusted sklearn artifacts."""

from __future__ import annotations

import hashlib
import io
import os
import re
import tempfile
from pathlib import Path
from typing import cast

from ml_framework.algorithms import Classifier


class ArtifactStore:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def _path(self, digest: str) -> Path:
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError("invalid artifact digest")
        return self.root / f"{digest}.joblib"

    def save(self, model: Classifier) -> str:
        return self.save_object(model)

    def save_object(self, model: object) -> str:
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
                if path.read_bytes() != payload:
                    raise ValueError("artifact content-address collision or corruption") from None
        finally:
            temporary.unlink(missing_ok=True)
        return digest

    def verify(self, digest: str) -> bytes:
        payload = self._path(digest).read_bytes()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError("artifact bytes do not match expected digest")
        return payload

    def load_trusted(self, digest: str) -> Classifier:
        """Only for this workspace's own artifacts, not arbitrary user-supplied files.

        Hash verification detects changes, not hostile pickle contents or authenticity.
        """

        return cast(Classifier, self.load_object_trusted(digest))

    def load_object_trusted(self, digest: str) -> object:
        import joblib

        payload = self.verify(digest)
        return cast(object, joblib.load(io.BytesIO(payload)))
