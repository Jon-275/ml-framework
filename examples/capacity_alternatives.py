"""Bound parsing, scoring and sorting work, retaining one complete assessment."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from itertools import batched
from time import perf_counter_ns
from typing import TYPE_CHECKING

import numpy as np
from ml_contracts import canonical_digest
from ml_contracts.sqlite import connect_sqlite

from examples import scale_comparison as serial
from examples.capacity_profiles import BATCH_ROWS

if TYPE_CHECKING:
    from pathlib import Path

    from ml_framework.assessment import Plan
    from numpy.typing import NDArray


def chunked_csv(path: Path, rows: int, width: int) -> NDArray[np.float64]:
    """Fill a fixed contiguous training array without a second full pandas frame."""
    import pandas as pd

    data = np.empty((rows, width + 4), dtype=np.float64)
    start = 0
    with pd.read_csv(path, header=None, dtype="float64", chunksize=BATCH_ROWS) as chunks:
        for chunk in chunks:
            stop = start + len(chunk)
            if stop > rows or chunk.shape[1] != width + 4 or len(chunk) > BATCH_ROWS:
                raise ValueError("input shape")
            data[start:stop] = chunk.to_numpy()
            start = stop
    if start != rows:
        raise ValueError("incomplete input")
    return data


def bounded_signature(
    path: Path, plan: Plan, features: serial.Batch, labels: tuple[float, ...]
) -> tuple[str, int]:
    """Spill the ranking index while retaining the original paired comparison and digest."""
    with closing(connect_sqlite(path, wal=False)) as db, db:
        db.execute("PRAGMA cache_size=-1024")
        db.execute("CREATE TABLE scores(key TEXT UNIQUE NOT NULL, value INTEGER NOT NULL)")
        db.execute("CREATE INDEX ranking ON scores(value DESC, key ASC)")
        for part in batched(features, BATCH_ROWS):
            result = serial.score(part)
            if tuple(k for k, _ in result) != tuple(k for k, _ in part):
                raise ValueError("partition mismatch")
            try:
                db.executemany("INSERT INTO scores VALUES(?, ?)", result)
            except sqlite3.IntegrityError:
                raise ValueError("duplicate key") from None
        split = perf_counter_ns()
        # Restore input order before pairing with labels, independent of index order.
        scores = tuple(db.execute("SELECT key, value FROM scores ORDER BY rowid"))
        report = serial.aggregate(plan, scores, labels)
        rank = db.execute("SELECT key FROM scores INDEXED BY ranking ORDER BY value DESC, key ASC")
        digest = canonical_digest(
            [
                [[k, v] for k, v in scores],
                [key for (key,) in rank],
                sum(v for _, v in scores),
                report.digest(),
            ]
        )
    return digest, split
