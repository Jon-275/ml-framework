"""Public data and model interfaces; integrations remain optional."""

from .data import DatasetSplit, DataSource, keys, normalize, split_dataset, table_digest

__version__ = "0.1.1"
__all__ = ["DataSource", "DatasetSplit", "keys", "normalize", "split_dataset", "table_digest"]
