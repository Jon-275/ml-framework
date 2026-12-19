"""Supply a closed expense ledger to the framework without installing a plugin."""

from collections.abc import Generator
from dataclasses import dataclass, field
from itertools import batched

import pandas as pd
from ml_contracts import DatasetSpec

_FIELDS = ("center", "known_at", "actual", "invoice", "memo")


@dataclass(frozen=True)
class ExpenseSource:
    """An immutable consumer extract. Actuals are text in integer US cents.

    The application supplies center, close timestamp, actual, invoice and memo
    in that order. Use None for missing values. Keep this example in the
    application alongside its extraction rules and approved source revision.
    """

    records: tuple[tuple[str | None, ...], ...] = field(repr=False)

    def batches(self, spec: DatasetSpec, *, batch_size: int) -> Generator[pd.DataFrame, None, None]:
        """Yield provisional cells in source order. Reject an invalid layout before coercion."""
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch size must be a positive integer")
        if not isinstance(self.records, tuple) or tuple(c.name for c in spec.columns) != _FIELDS:
            raise ValueError("expected a closed expense extract and matching columns")
        for group in batched(self.records, batch_size):
            for row in group:
                if (
                    not isinstance(row, tuple)
                    or len(row) != len(_FIELDS)
                    or any(cell is not None and not isinstance(cell, str) for cell in row)
                ):
                    raise ValueError("expected one text or null value per expense field")
            yield pd.DataFrame(group, columns=list(_FIELDS), dtype=object)
