"""Public interfaces. Load dataframe support when a caller requests it."""

from typing import TYPE_CHECKING

__version__ = "1.5.0.dev1"
__all__ = [
    "DataSource",
    "DatasetSplit",
    "Model",
    "keys",
    "normalize",
    "split_dataset",
    "table_digest",
]

if TYPE_CHECKING:
    from .data import DatasetSplit, DataSource, keys, normalize, split_dataset, table_digest
    from .model import Model
else:

    def __getattr__(name: str) -> object:
        """Resolve the existing data API lazily for comparison-only processes."""
        if name not in __all__:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        if name == "Model":
            from .model import Model

            return Model
        from . import data

        return getattr(data, name)

    def __dir__() -> list[str]:
        """Expose lazy names to interactive completion."""
        return sorted(set(globals()).union(__all__))
