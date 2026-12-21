"""Concrete local storage adapters."""

from .snapshots import (
    DuckDBSource,
    FileSource,
    SnapshotManifest,
    SnapshotNotFoundError,
    SnapshotStore,
    replace_source,
)

__version__ = "1.5.0.dev1"
__all__ = [
    "DuckDBSource",
    "FileSource",
    "SnapshotManifest",
    "SnapshotNotFoundError",
    "SnapshotStore",
    "replace_source",
]
