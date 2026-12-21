"""Profile a synthetic paired comparison. See engineering/roadmap/scaling.md."""

from __future__ import annotations

import csv
import multiprocessing
import os
import resource
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from typing import TYPE_CHECKING

from ml_contracts import canonical_digest
from ml_framework.assessment import Assessment, Plan, Prediction, compare, example

if TYPE_CHECKING:
    from collections.abc import Iterator

type Batch = tuple[tuple[str, int], ...]
SIZES = (100, 1000, 10000)
# The later capacity study reuses inputs and signature without extending the published matrix.
CAPACITY_SIZES = (10000, 40000, 80000)
MODES = ("serial", "batch", "pool")
HEADER = (
    "rows",
    "mode",
    "repeat",
    "input_ms",
    "score_ms",
    "aggregate_ms",
    "store_ms",
    "total_ms",
    "parent_mib",
    "child_mib",
    "digest",
)


def inputs(n: int) -> tuple[Plan, Batch, tuple[float, ...]]:
    """Create one heavy entity and two groups with disjoint training identities."""
    plan, _ = example()
    original = plan.population[0]
    members = []
    for i in range(n):
        unit = 0 if i < n // 4 else 1 + (i - n // 4) % (n // 2 - 1)
        members.append(
            original.model_copy(
                update=dict(
                    key=f"k{i:05}",
                    entity=f"u{unit}",
                    group=f"g{unit % 2}",
                    outcome_at=original.outcome_at + timedelta(seconds=i),
                )
            )
        )
    panel = plan.model_copy(update=dict(population=tuple(members), required_groups=("g0", "g1")))
    features = tuple((m.key, (i * 13) % 47) for i, m in enumerate(members))
    labels = tuple(float((i * 7) % 11 < 5) for i in range(n))
    return panel, features, labels


def score(batch: Batch) -> Batch:
    """Calculate synthetic scores in integer percentage points without any labels."""
    return tuple((key, 1 + (feature * 17) % 97) for key, feature in batch)


def dispatch(parts: list[Batch], mode: str) -> Iterator[Batch]:
    """Only pass synthetic keys and features to workers. Propagate failures."""
    if mode == "pool":
        with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn")) as pool:
            yield from pool.map(score, parts, timeout=120)
    else:
        yield from map(score, parts)


def scored(features: Batch, mode: str) -> Batch:
    """Require complete coverage, then reconstruct the original input order."""
    parts = (
        [features]
        if mode == "serial"
        else [features[i : i + 128] for i in range(0, len(features), 128)][::-1]
    )
    results: dict[str, int] = {}
    for part, output in zip(parts, dispatch(parts, mode), strict=True):
        if len(output) != len(part) or {key for key, _ in output} != {key for key, _ in part}:
            raise ValueError("partition mismatch")
        results.update(output)
    if len(results) != len(features):
        raise ValueError("duplicate key")
    return tuple((key, results[key]) for key, _ in features)


def rank(scores: Batch) -> tuple[str, ...]:
    """Rank globally with a deterministic tie break."""
    return tuple(key for key, _ in sorted(scores, key=lambda item: (-item[1], item[0])))


def aggregate(plan: Plan, scores: Batch, labels: tuple[float, ...]) -> Assessment:
    """Compute a single paired entity interval over the complete roster."""
    rows = tuple(
        Prediction(key=k, actual=y, candidate=value / 100, reference=0.5)
        for (k, value), y in zip(scores, labels, strict=True)
    )
    return compare(plan, rows)


def signature(plan: Plan, features: Batch, labels: tuple[float, ...], mode: str) -> tuple[str, int]:
    """Bind every score, rank, total and assessment including its lower bound."""
    scores = score(features) if mode == "serial" else scored(features, mode)
    split = perf_counter_ns()
    report = aggregate(plan, scores, labels)
    digest = canonical_digest(
        [
            [[k, v] for k, v in scores],
            [k for k in rank(scores)],
            sum(v for _, v in scores),
            report.digest(),
        ]
    )
    return digest, split


def save(path: Path, digest: str) -> None:
    """Pin and verify a disposable local receipt with one writer."""
    expected = digest.encode()
    with path.open("xb") as stream:
        stream.write(expected)
        stream.flush()
        os.fsync(stream.fileno())
    if path.read_bytes() != expected:
        raise ValueError("receipt mismatch")


def trial(n: int, mode: str, repeat: int) -> tuple[object, ...]:
    """Return measurements only after cleanup and exact serial reconciliation."""
    if (
        n not in SIZES
        or mode not in MODES
        or repeat not in (1, 2, 3)
        or sys.platform not in ("linux", "darwin")
    ):
        raise ValueError("unknown settings")
    with TemporaryDirectory() as root:
        start = perf_counter_ns()
        plan, features, labels = inputs(n)
        prepared = perf_counter_ns()
        digest, split = signature(plan, features, labels, mode)
        combined = perf_counter_ns()
        save(Path(root) / "receipt", digest)
        end = perf_counter_ns()
        divisor = 1048576 if sys.platform == "darwin" else 1024
        peaks = [
            round(resource.getrusage(who).ru_maxrss / divisor, 2)
            for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
        ]
        if digest != signature(plan, features, labels, "serial")[0]:
            raise ValueError("different comparison")
    times = [
        round(t / 1e6, 4)
        for t in (prepared - start, split - prepared, combined - split, end - combined, end - start)
    ]
    return n, mode, repeat, *times, *peaks, digest


def main(args: list[str]) -> int:
    """Emit one aggregate CSV sample. Withhold failed runs."""
    try:
        count, mode, repetition = args
        sample = trial(int(count), mode, int(repetition))
    except (OSError, ValueError, TypeError, ArithmeticError, RuntimeError, KeyError):
        print("Scaling trial failed. No measurement was published.", file=sys.stderr)
        return 2
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerow(sample)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
