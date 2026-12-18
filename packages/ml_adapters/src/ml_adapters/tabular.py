"""Task-specific numeric/cluster output tables with shared atomic retry semantics."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from ml_framework.tabular_outputs import TabularTask, normalize_tabular, tabular_digest

from .duckdb_store import RunOutputLayout, RunOutputStore


def layout(task: TabularTask) -> RunOutputLayout:
    """The tables for ``task``: ``<task>_sets`` and ``<task>_rows``.

    Raises:
        ValueError: ``task`` is not regression or clustering.
    """
    if task not in ("regression", "clustering"):
        raise ValueError("unsupported tabular output task")
    value, sql_type = (
        ("prediction", "DOUBLE") if task == "regression" else ("cluster_id", "INTEGER")
    )
    return RunOutputLayout(
        sets_table=f"{task}_sets",
        rows_table=f"{task}_rows",
        columns=(("row_key", "VARCHAR"), (value, sql_type)),
        row_key=("row_key",),
        conflict_message="same-run tabular output conflict or corrupted rows",
    )


class TabularStore(RunOutputStore):
    """Regression predictions or cluster assignments per model, version and run."""

    def __init__(self, database: Path, task: TabularTask) -> None:
        """Open (or create) the tables for ``task`` in ``database``.

        Raises:
            ValueError: ``task`` is not regression or clustering.
        """
        tables = layout(task)
        self.task = task
        self.value = tables.columns[1][0]
        super().__init__(database, tables)

    def prepare(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Check and normalize the output rows for the task."""
        return normalize_tabular(frame, self.task)

    def digest(self, frame: pd.DataFrame) -> str:
        """The tabular digest of ``frame`` for the task."""
        return tabular_digest(frame, self.task)
