"""Concrete local storage adapters."""

from .snapshots import (
    DuckDBSource,
    FileSource,
    SnapshotManifest,
    SnapshotNotFoundError,
    SnapshotStore,
    replace_source,
)

__version__ = "1.3.0"
__all__ = [
    "DuckDBSource",
    "FileSource",
    "SnapshotManifest",
    "SnapshotNotFoundError",
    "SnapshotStore",
    "replace_source",
]
