"""Concrete local storage adapters."""

from .snapshots import (
    DuckDBSource,
    FileSource,
    SnapshotManifest,
    SnapshotNotFoundError,
    SnapshotStore,
    replace_source,
)

__version__ = "1.1.1"
__all__ = [
    "DuckDBSource",
    "FileSource",
    "SnapshotManifest",
    "SnapshotNotFoundError",
    "SnapshotStore",
    "replace_source",
]
