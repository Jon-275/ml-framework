"""Bound parsing, scoring and sorting work, retaining one complete assessment."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
from heapq import merge
from itertools import batched, groupby
from operator import attrgetter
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


@dataclass(frozen=True)
class Point:
    """One synthetic signed amount at an event tick, revision and publication tick."""

    key: str
    event: int
    known: int
    revision: int
    cents: int
    outcome: int


@dataclass(frozen=True)
class Replay:
    """One logical panel across partitions. The AUC diagnostic covers the entire panel."""

    train: tuple[str, ...]
    purged: tuple[str, ...]
    test: tuple[str, ...]
    order: tuple[str, ...]
    total: int
    auc: tuple[int, int] | None
    digest: str


def replay_partitions(
    shards: tuple[tuple[Point, ...], ...], *, through: int, split: int, purge: int
) -> Replay:
    """Select the newest available revision per event and rank globally with exact ties."""
    if any(type(x) is not int for x in (through, split, purge)) or purge < 0 or split > through:
        raise ValueError("invalid cut")
    selected = []
    for key, group in groupby(
        merge(
            *(sorted(shard, key=attrgetter("key", "revision")) for shard in shards),
            key=attrgetter("key", "revision"),
        ),
        key=attrgetter("key"),
    ):
        latest = None
        for row in group:
            if row.known > through:
                continue
            if (
                not key
                or any(
                    type(x) is not int
                    for x in (row.event, row.known, row.revision, row.cents, row.outcome)
                )
                or row.event > row.known
                or row.outcome not in (0, 1)
            ):
                raise ValueError("invalid event")
            if latest:
                if latest.revision == row.revision:
                    raise ValueError("duplicate revision")
                if latest.event != row.event or latest.known > row.known:
                    raise ValueError("changed event or reversed revision")
            latest = row
        if latest:
            selected.append(latest)
    if not selected:
        raise ValueError("empty panel")
    ranked = sorted(selected, key=lambda p: (-p.cents, p.key))
    positives = negatives = wins = 0
    for _, block in groupby(ranked, key=attrgetter("cents")):
        labels = [r.outcome for r in block]
        hits = sum(labels)
        misses = len(labels) - hits
        wins += misses * (2 * positives + hits)
        positives += hits
        negatives += misses
    auc = Fraction(wins, 2 * positives * negatives) if positives and negatives else None
    digest = canonical_digest(
        {
            "through": through,
            "split": split,
            "purge": purge,
            "records": [[p.key, p.event, p.revision, p.known, p.cents, p.outcome] for p in ranked],
        }
    )
    return Replay(
        tuple(p.key for p in selected if p.event < split - purge),
        tuple(p.key for p in selected if split - purge <= p.event < split),
        tuple(p.key for p in selected if p.event >= split),
        tuple(p.key for p in ranked),
        sum(p.cents for p in selected),
        None if auc is None else auc.as_integer_ratio(),
        digest,
    )
