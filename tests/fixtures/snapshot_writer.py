"""Local child process for the synthetic snapshot recovery drill."""

import os
import sys
from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from ml_adapters import FileSource
from ml_contracts import ColumnSpec, DatasetSpec, Expectations, SourceDeclaration, SplitSpec
from ml_contracts.intake import ControlTotal
from ml_delivery.intake import freeze_batches


class InterruptedSource(FileSource):
    """Exit when the consumer requests the batch after the first write."""

    def batches(self, spec: DatasetSpec, *, batch_size: int) -> Generator[pd.DataFrame, None, None]:
        stream = super().batches(spec, batch_size=batch_size)
        yield next(stream)
        os._exit(71)


def main(action: str) -> None:
    """Freeze synthetic orders with a single controlled interruption or changed value."""
    if action not in {"batch", "before", "after", "reverse", "repeat", "changed"}:
        raise ValueError("unknown drill action")
    root = Path.cwd()
    workspace = root / "lab"
    if "PARENT_TEST_MARKER" in os.environ or not workspace.is_dir() or Path.home() != root:
        raise RuntimeError("expected isolated test workspace")
    spec = DatasetSpec(
        dataset_id="orders",
        columns=(ColumnSpec(name="id", dtype="string"), ColumnSpec(name="amount", dtype="integer")),
        primary_key=("id",),
        features=("amount",),
        split=SplitSpec(strategy="random"),
    )
    declared = SourceDeclaration(
        source_version="source-1",
        preparation_revision="import-1",
        close_revision="ledger-7",
        units={"id": "id", "amount": "usd-cent"},
    )
    owner = Expectations(
        dataset=spec,
        declaration=declared,
        expected_rows=20,
        controls=(ControlTotal(column="amount", expected="210"),),
    )
    path = root / f"orders-{action}.csv"
    keys = list(range(1, 21))
    if action == "reverse":
        keys.reverse()
    amounts = keys.copy()
    if action == "changed":
        amounts[0], amounts[1] = amounts[1], amounts[0]
    with path.open("x", encoding="utf-8") as stream:
        stream.write("id,amount\n")
        for key, value in zip(keys, amounts, strict=True):
            stream.write(f"{key:03},{value}\n")
    data = InterruptedSource(path) if action == "batch" else FileSource(path)
    rename = os.rename

    def publish(src: Path, dst: Path) -> None:
        target = dst == workspace / "snapshots" / "orders"
        if target and action == "before":
            os._exit(72)
        rename(src, dst)
        if target and action == "after":
            os._exit(73)

    with patch("os.rename", publish):
        try:
            result = freeze_batches(
                workspace,
                data,
                declared,
                owner,
                "orders",
                as_of=datetime(2026, 1, 1, tzinfo=UTC),
                batch_size={"reverse": 7, "repeat": 4}.get(action, 3),
            )
        except ValueError as exc:
            if (
                action == "changed"
                and str(exc) == "snapshot ID already binds different data or lineage"
            ):
                raise SystemExit(74) from None
            raise
    print(result.digest())


if __name__ == "__main__":
    main(sys.argv[1])
