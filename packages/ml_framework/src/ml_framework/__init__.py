"""Public interfaces. Load dataframe support when a caller requests it."""

from typing import TYPE_CHECKING

__version__ = "0.2.0.dev0"
__all__ = ["DataSource", "DatasetSplit", "keys", "normalize", "split_dataset", "table_digest"]

if TYPE_CHECKING:
    from .data import DatasetSplit, DataSource, keys, normalize, split_dataset, table_digest
else:

    def __getattr__(name: str) -> object:
        """Resolve the existing data API lazily for comparison-only processes."""
        if name not in __all__:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        from . import data

        return getattr(data, name)

    def __dir__() -> list[str]:
        """Expose lazy names to interactive completion."""
        return sorted(set(globals()).union(__all__))
