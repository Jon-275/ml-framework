"""Measure a disposable local binary workflow. See engineering/roadmap/storage.md."""

from __future__ import annotations

import csv
import hashlib
import resource
import sqlite3
import sys
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from ml_adapters import SnapshotStore
from ml_adapters.registry import ReleaseRegistry
from ml_contracts.sqlite import connect_sqlite
from ml_delivery.demo import demo_model, demo_policy, prepare_demo
from ml_delivery.runner import RunResult, run_experiment

COLUMNS = (
    "rows",
    "repeat",
    "train",
    "validate",
    "reserved",
    "prepare_ms",
    "first_ms",
    "retry_ms",
    "copy_ms",
    "verify_ms",
    "restored_retry_ms",
    "workspace_bytes",
    "peak_mib",
)
SIZES = (180, 1311, 1500, 8800, 17379)
RUN = "local-workload"


def inventory(root: Path) -> dict[Path, tuple[int, bytes]]:
    """Pin every file of the closed private workspace before any copy is read."""
    files = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("unexpected link")
        if path.is_file():
            with path.open("rb") as stream:
                files[path.relative_to(root)] = (
                    path.stat().st_size,
                    hashlib.file_digest(stream, "sha256").digest(),
                )
    return files


def _check(root: Path, result: RunResult, rows: int) -> None:
    """Require one successful journal attempt, complete row counts and no active model."""
    database = root / "control.sqlite"
    with closing(connect_sqlite(database, read_only=True)) as db:
        attempts = db.execute(
            "SELECT attempt,state FROM attempts WHERE run_id=?", (RUN,)
        ).fetchall()
    if (
        attempts != [(1, "succeeded")]
        or result.prediction_rows != rows
        or result.training_rows + result.validation_rows + result.audit_rows_reserved != rows
        or ReleaseRegistry(database).active(result.model_id) is not None
    ):
        raise ValueError("unexpected local state")


def _timed[T](action: Callable[[], T]) -> tuple[T, float]:
    """Measure elapsed wall time including any wait for the operating system."""
    start = perf_counter_ns()
    value = action()
    return value, round((perf_counter_ns() - start) / 1_000_000, 3)


def measure(rows: int, repeat: int) -> tuple[int | float, ...]:
    """Return aggregate timings for one fresh process and a checked quiescent restore."""
    if rows not in SIZES or repeat not in (1, 2, 3) or sys.platform not in ("darwin", "linux"):
        raise ValueError("unsupported trial")
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve() / "original"
        restored = root.with_name("copy")
        prepared, prep = _timed(lambda: prepare_demo(root, rows, 7))
        snapshot = prepared["database_snapshot"]
        manifest, _ = SnapshotStore(root / "snapshots").load(snapshot)
        model = demo_model(manifest.spec)
        policy = demo_policy(min_events=10)

        def run(folder: Path) -> RunResult:
            """Reuse the same model, policy, snapshot and job identity on each replay."""
            return run_experiment(folder, model, policy, snapshot, RUN)

        receipt, first = _timed(lambda: run(root))
        replay, retry = _timed(lambda: run(root))
        if replay != receipt:
            raise ValueError("retry changed receipt")
        _check(root, receipt, rows)
        retained = inventory(root)
        _, copy_ms = _timed(lambda: copytree(root, restored))
        copied, verify_ms = _timed(lambda: inventory(restored))
        if retained != copied:
            raise ValueError("restore differs")
        resumed, restore_ms = _timed(lambda: run(restored))
        if resumed != receipt:
            raise ValueError("restored receipt differs")
        _check(restored, resumed, rows)
        size = sum(item[0] for item in retained.values())
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        mib = peak / (1048576 if sys.platform == "darwin" else 1024)
        return (
            rows,
            repeat,
            receipt.training_rows,
            receipt.validation_rows,
            receipt.audit_rows_reserved,
            prep,
            first,
            retry,
            copy_ms,
            verify_ms,
            restore_ms,
            size,
            round(mib, 2),
        )


def main(args: list[str]) -> int:
    """Write no data row until the private trial and cleanup both succeed."""
    try:
        rows, repeat = args
        result = measure(int(rows), int(repeat))
    except (ValueError, TypeError, RuntimeError, OSError, sqlite3.Error):
        print("Local trial failed. No measurement was published.", file=sys.stderr)
        return 1
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerow(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
