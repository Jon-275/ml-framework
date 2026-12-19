"""Measure a reviewed, fixed, unpacked installation once at registration."""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import stat
import sys
from dataclasses import dataclass
from importlib.machinery import PathFinder
from pathlib import Path


def _regular(root: Path, relative: Path) -> Path:
    """Reject links and special files before opening any payload or manifest."""
    path = root / relative
    if path.resolve(strict=True) != path or not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("Expected an ordinary installed file")
    return path


def _measure(folder: Path) -> dict[Path, str]:
    """Verify the recorded payload against disk, including helpers and packaged data."""
    root = folder.parent.resolve(strict=True)
    if not folder.name.endswith(".dist-info"):
        raise ValueError("Expected unpacked wheel metadata")
    # Distribution.files silently omits missing files on Python 3.12.
    record = _regular(root, Path(folder.name) / "RECORD")
    payload: dict[Path, str] = {}
    seen: set[str] = set()
    with record.open(encoding="utf-8", newline="") as manifest:
        for name, expected, size in csv.reader(manifest, strict=True):
            relative = Path(name)
            if (
                not relative.parts
                or relative.is_absolute()
                or relative.as_posix() != name
                or ".." in relative.parts
                or "\\" in name
                or name in seen
            ):
                raise ValueError("Invalid wheel inventory")
            seen.add(name)
            if relative.parts[0] == folder.name or "__pycache__" in relative.parts:
                continue
            path = _regular(root, relative)
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").digest()
            actual = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
            if expected != "sha256=" + actual or size != str(path.stat().st_size):
                raise ValueError("Installed payload differs from wheel inventory")
            payload[path] = actual
    return payload


@dataclass(frozen=True)
class ProviderIdentity:
    """The declaring installation and target module for one staged class."""

    folder: Path
    module: str

    def measure(self) -> dict[Path, str]:
        """Check the import path without executing a shadowed module or package."""
        payload = _measure(self.folder)
        search = None
        name = ""
        for component in self.module.split("."):
            name = f"{name}.{component}" if name else component
            loaded = sys.modules.get(name)
            spec = loaded.__spec__ if loaded else PathFinder.find_spec(name, search)
            if spec is None or not spec.origin or Path(spec.origin).resolve() not in payload:
                raise ValueError("Target outside installed payload")
            if loaded and _origin(name) not in payload:
                raise ValueError("Loaded target outside installed payload")
            search = spec.submodule_search_locations
        return payload

    def bind(self, payload: dict[Path, str], cls: type, fingerprint: str) -> str:
        """Include the defining class, re-export and root-independent file identities."""
        root = self.folder.parent.resolve(strict=True)
        origins = [_origin(name) for name in (self.module, cls.__module__)]
        if any(path not in payload for path in origins):
            raise ValueError("Class outside installed payload")
        files = sorted(
            (path.relative_to(root).as_posix(), value) for path, value in payload.items()
        )
        data = [
            "provider-v1",
            fingerprint,
            [p.relative_to(root).as_posix() for p in origins],
            files,
        ]
        return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def _origin(name: str) -> Path:
    """Locate the module actually imported in this process."""
    path = sys.modules[name].__file__
    if not path:
        raise ValueError("Missing installed module")
    return Path(path).resolve(strict=True)
