"""Measure the legacy 1,500-row renewal source baseline on an idle reference Mac.

From a clean checkout run .venv/bin/python -m scripts.benchmark_workflow NEW_DIRECTORY.
Each attempt writes private synthetic observations there. A hold leaves diagnostics.
Use a fresh destination to retry, keeping the previous receipt. Only compare matched
phases after repeating both sides on the same host. No capacity limit is inferred.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import plistlib
import re
import shutil
import signal
import stat
import subprocess
import sys
import uuid
import warnings
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter_ns, process_time_ns
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from examples.capacity_profiles import Host, observe

if TYPE_CHECKING:
    from ml_delivery.runner import RunResult

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/fixtures/workflow/legacy.json"
GIB = 2**30
WARMUPS, REPETITIONS = 2, 20
THREADS = dict.fromkeys(
    (
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ),
    "1",
)
COUNTERS = (
    "wall_ns",
    "cpu_ns",
    "rss_bytes",
    "threads",
    "output_bytes",
    "temporary_bytes",
    "warnings",
    "retries",
)
IDENTITY = (
    "input",
    "csv",
    "mapping",
    "model",
    "policy",
    "split",
    "prediction",
    "decision",
    "runtime",
)
type Record = dict[str, Any]
type Metrics = dict[str, dict[str, int]]


def phases(mode: str) -> tuple[str, ...]:
    """Keep startup separate. The complete run includes the four instrumented subcalls."""
    return (("startup",) if mode == "cold" else ()) + (
        "validation",
        "freeze",
        "transformation",
        "fit",
        "inference",
        "evidence",
        "run_inclusive",
        "cached_run",
        "render",
        "manifest",
        "readback",
    )


def digest(data: object) -> str:
    """Bind a finite JSON value independently of whitespace."""
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _sha(path: Path) -> str:
    """Hash the actual saved bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save(path: Path, value: object) -> None:
    """Create an immutable JSON file and flush its contents before continuing."""
    with path.open("x") as stream:
        json.dump(value, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())


def _files(folder: Path, *, live: bool = False, optional: bool = False) -> int:
    """Count regular files without treating a failed directory scan as an empty sample."""
    try:
        mode = folder.lstat().st_mode
    except FileNotFoundError:
        if optional:
            return 0
        raise
    if not stat.S_ISDIR(mode):
        raise ValueError("expected a storage directory")
    total = 0
    with os.scandir(folder) as entries:
        for entry in entries:
            try:
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISDIR(info.st_mode):
                    total += _files(Path(entry.path), live=live)
                elif stat.S_ISREG(info.st_mode):
                    total += info.st_size
                else:
                    raise ValueError("unexpected storage entry")
            except FileNotFoundError:
                # The supervisor can observe the worker releasing a temporary entry.
                if not live:
                    raise
    return total


def _probe(*args: str) -> str:
    """Bound each local OS counter read."""
    return subprocess.check_output(args, text=True, timeout=3, stderr=subprocess.DEVNULL).strip()


def _boundary(root: Path, *, exported: bool = False) -> dict[str, int]:
    """Sample the worker at phase exit, including native threads."""
    pid = str(os.getpid())
    if sys.platform == "darwin":
        threads = len(_probe("/bin/ps", "-M", "-p", pid).splitlines()) - 1
    else:
        threads = len(list(Path("/proc/self/task").iterdir()))
    return dict(
        rss_bytes=int(_probe("/bin/ps", "-p", pid, "-o", "rss=")) * 1024,
        threads=threads,
        output_bytes=_files(root / "export", optional=not exported),
        temporary_bytes=_files(root / "scratch"),
    )


def verify_export(root: Path, receipt: Record, run: RunResult) -> None:
    """Verify the fresh run, frozen source and both exported payloads before timing readback."""
    directory = root / "export"
    saved = json.loads((directory / "manifest.json").read_bytes())
    if (
        saved != receipt
        or saved["run_digest"] != run.digest()
        or saved["prediction_digest"] != run.prediction_digest
        or saved["snapshot_digest"] != run.snapshot_manifest_digest
        or saved["split_digest"] != run.split_digest
        or saved["authorized"] is not False
        or _sha(directory / "scores.csv") != saved["csv_sha256"]
        or _sha(directory / "comparison.md") != saved["comparison_sha256"]
    ):
        raise ValueError("stale renewal export")


def _check_rows(root: Path, run: RunResult, receipt: Record) -> None:
    """Rebuild the keyed prediction digest and compare each partition to the T00 oracle."""
    import pandas as pd
    from ml_contracts import canonical_digest
    from ml_framework.outputs import prediction_digest

    expected = json.loads(GOLDEN.read_bytes())["renewal"]
    with (root / "export/scores.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    keys = [r["row_key"] for r in rows]
    scores = [float(r["score"]) for r in rows]
    reconstructed = pd.DataFrame(
        dict(row_key=keys, predicted_label=[int(p >= 0.5) for p in scores], probability=scores)
    )
    if (
        len(rows) != run.prediction_rows
        or len(rows) != receipt["rows"]
        or len(rows) != 1500
        or prediction_digest(reconstructed) != run.prediction_digest
        or run.logical_data_digest != expected["input"]
        or run.split_digest != expected["split"]
        or run.decision.status != expected["verdict"]
        or run.decision.reason != expected["reason"]
        or not math.isclose(
            run.candidate.score, expected["candidate"], rel_tol=1e-10, abs_tol=1e-12
        )
    ):
        raise ValueError("stale renewal observations")
    for name, partition in expected["partitions"].items():
        members = [r["row_key"] for r in rows if r["partition"] == name]
        if (
            len(members) != receipt["partitions"][name]
            or canonical_digest([*members]) != partition["keys"]
        ):
            raise ValueError("stale renewal partition")


def renewal(root: Path, started: int | None) -> tuple[Metrics, dict[str, str]]:
    """Execute a fresh legacy workflow in a private, single-threaded worker only."""
    root.mkdir(mode=0o700)
    (root / "scratch").mkdir()
    measurements: Metrics = {}
    stack: list[str] = []
    marker = root / "active"

    @contextmanager
    def phase(name: str) -> Iterator[None]:
        """Time the operation itself. A separate supervisor also samples the process group."""
        if name in measurements:
            raise ValueError("duplicate phase")
        stack.append(name)
        marker.write_text(f"{root.name}/{name}")
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            wall, cpu = perf_counter_ns(), process_time_ns()
            yield
            elapsed, used = perf_counter_ns() - wall, process_time_ns() - cpu
        stack.pop()
        marker.write_text(f"{root.name}/{stack[-1]}" if stack else "")
        if name == "startup" and started is not None:
            elapsed, used = perf_counter_ns() - started, process_time_ns()
        measurements[name] = dict(
            wall_ns=elapsed,
            cpu_ns=used,
            warnings=len(seen),
            retries=0,
            **_boundary(root, exported=name in ("render", "manifest", "readback")),
        )

    def timed(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Instrument the worker's existing calls without changing arguments or returned values."""

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            """Return the original result unchanged."""
            with phase(name):
                return fn(*args, **kwargs)

        return wrapped

    with phase("startup"):
        from ml_delivery import intake, runner
        from ml_delivery.promotion_evidence import tabular_gain
        from ml_framework.training import score_binary
        from sklearn.compose import ColumnTransformer
        from sklearn.linear_model import LogisticRegression

    if started is None:
        del measurements["startup"]
    directory = root / "decision"
    source, mapping = directory / "example.csv", directory / "fields.json"
    intake.init_decision(directory, rows=1500)
    source_pin = _sha(source)
    with phase("validation"):
        package = intake.load_decision(directory)
        check = intake.inspect_data(source, mapping)
        if check["issues"] or check["valid_rows"] != 1500:
            raise ValueError("invalid renewal source")
    with phase("freeze"):
        frozen = intake.freeze_data(root, source, mapping, "train")
    args = (root, package.models[0], package.policies[0], "train", "fit")
    with (
        patch.object(
            ColumnTransformer,
            "fit_transform",
            timed("transformation", ColumnTransformer.fit_transform),
        ),
        patch.object(LogisticRegression, "fit", timed("fit", LogisticRegression.fit)),
        patch.object(runner, "score_binary", timed("inference", score_binary)),
        patch.object(runner, "tabular_gain", timed("evidence", tabular_gain)),
        phase("run_inclusive"),
    ):
        run = runner.run_experiment(*args)
    with phase("cached_run"):
        if runner.run_experiment(*args) != run or run.snapshot_manifest_digest != frozen.digest():
            raise ValueError("cache mismatch")
    _save(root / "run.json", run.model_dump(mode="json"))
    with phase("render"):
        receipt = intake.export_scores(root, directory, "fit", root / "export")
    with phase("manifest"):
        verify_export(root, receipt, run)
    with phase("readback"):
        _check_rows(root, run, receipt)
        if _sha(source) != source_pin:
            raise ValueError("source changed during renewal")
    return measurements, dict(
        input=run.logical_data_digest,
        csv=source_pin,
        mapping=package.mapping.digest(),
        model=run.model_contract_digest,
        policy=package.policies[0].digest(),
        split=run.split_digest,
        prediction=run.prediction_digest,
        decision=digest([run.decision.status, run.decision.reason]),
        runtime=run.runtime_digest,
    )


def _stats(values: list[int]) -> Record:
    """Use the ordinary median, nearest-rank p95 and median absolute deviation."""
    center = median(values)
    return dict(
        n=len(values),
        p50=center,
        p95=sorted(values)[math.ceil(0.95 * len(values)) - 1],
        mad=median(abs(v - center) for v in values),
    )


def summarize(samples: list[Record], attempt: str) -> Record:
    """Reconcile full ordered observations, including warmups, before producing any figure."""
    count = WARMUPS + REPETITIONS
    if len(samples) != 2 * count:
        raise ValueError("incomplete series")
    identity = samples[0]["identity"]
    if set(identity) != set(IDENTITY) or any(
        not re.fullmatch("[a-f0-9]{64}", v) for v in identity.values()
    ):
        raise ValueError("invalid input identity")
    pids = [row["pid"] for row in samples]
    if (
        any(type(pid) is not int or pid <= 0 for pid in pids)
        or len(set(pids[: count + 1])) != count + 1
        or len(set(pids[count:])) != 1
    ):
        raise ValueError("cold launches or warm reuse unverifiable")
    result = {}
    for index, mode in enumerate(("cold", "warm")):
        group = samples[index * count : (index + 1) * count]
        for i, row in enumerate(group):
            if (
                row["attempt"] != attempt
                or row["mode"] != mode
                or row["identity"] != identity
                or row["repeat"] != i
                or row["call"] != (i if index else 0)
                or row["launch"] != str(count + 1 if index else i + 1)
                or set(row["phases"]) != set(phases(mode))
            ):
                raise ValueError("stale or reordered sample")
            for counters in row["phases"].values():
                if (
                    set(counters) != set(COUNTERS)
                    or any(type(v) is not int or v < 0 for v in counters.values())
                    or not 0 < counters["rss_bytes"] <= 4 * GIB
                    or not 0 < counters["wall_ns"] <= 600 * 10**9
                    or not counters["threads"]
                    or counters["temporary_bytes"] > GIB
                ):
                    raise ValueError("invalid counters")
        result[mode] = {
            phase: {
                key: _stats([r["phases"][phase][key] for r in group[WARMUPS:]]) for key in COUNTERS
            }
            for phase in phases(mode)
        }
    return result


def publish(path: Path, plan: Record, samples: list[Record]) -> None:
    """Refuse overwrite. Only a complete, reconciled readback receives a receipt."""
    _save(path / "plan.json", plan)
    _save(path / "samples.json", samples)
    key = digest(plan)
    summary = summarize(json.loads((path / "samples.json").read_bytes()), key)
    if json.loads((path / "plan.json").read_bytes()) != plan:
        raise ValueError("changed plan")
    if json.loads((path / "samples.json").read_bytes()) != samples:
        raise ValueError("changed samples")
    _save(
        path / "complete.json",
        dict(attempt=key, samples=_sha(path / "samples.json"), summary=summary),
    )


def readback(path: Path, key: str) -> Record:
    """Validate the expected attempt and recompute all summaries from the saved bytes."""
    if (path / "hold.json").exists():
        raise ValueError("attempt held")
    receipt = json.loads((path / "complete.json").read_bytes())
    saved = (path / "samples.json").read_bytes()
    if digest(json.loads((path / "plan.json").read_bytes())) != key or receipt != dict(
        attempt=key,
        samples=hashlib.sha256(saved).hexdigest(),
        summary=summarize(json.loads(saved), key),
    ):
        raise ValueError("stale or damaged series")
    return dict(receipt["summary"])


def admit(host: Host, free_bytes: int) -> None:
    """Hold when counters, headroom or scratch space cannot support the reference cell."""
    if host.available_gib < 0.25 * host.memory_gib:
        raise ValueError("less than 25% memory headroom")
    if host.holds():
        raise ValueError(", ".join(host.holds()))
    if free_bytes < 2 * GIB:
        raise ValueError("insufficient scratch")


def _worker(path: Path, mode: str, repeat: int, key: str, start: int) -> None:
    """Use a single process for all warm calls and a distinct process per cold call."""
    import tempfile

    launch = WARMUPS + REPETITIONS + 1 if mode == "warm" else repeat + 1
    for call in range(WARMUPS + REPETITIONS if mode == "warm" else 1):
        i = repeat + call
        work = path / f"run-{i}"
        tempfile.tempdir = str(work / "scratch")
        values, identity = renewal(work, start if mode == "cold" else None)
        from threadpoolctl import threadpool_info

        if any(pool["num_threads"] != 1 for pool in threadpool_info()):
            raise ValueError("native pool limit")
        _save(
            path / f"{call}.json",
            dict(
                attempt=key,
                mode=mode,
                repeat=i,
                call=call,
                launch=str(launch),
                pid=os.getpid(),
                phases=values,
                identity=identity,
            ),
        )
        shutil.rmtree(work)


def _power() -> str:
    """Observe power without logging battery or hardware identifiers."""
    return _probe("/usr/bin/pmset", "-g", "batt").splitlines()[0]


def _tree(group: int) -> int:
    """Sum resident bytes across the isolated process group, including descendants."""
    lines = _probe("/bin/ps", "-axo", "pgid=,rss=").splitlines()
    return 1024 * sum(
        int(rss) for pgid, rss in (line.split() for line in lines) if int(pgid) == group
    )


def _stop(child: subprocess.Popen[bytes]) -> None:
    """Terminate the private process group and verify cleanup before returning."""
    try:
        os.killpg(child.pid, signal.SIGTERM)
        child.wait(timeout=5)
    except ProcessLookupError:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait(timeout=5)
    if _tree(child.pid):
        os.killpg(child.pid, signal.SIGKILL)
        if _tree(child.pid):
            raise RuntimeError("unverified cleanup")


def _launch(
    path: Path, mode: str, repeat: int, key: str, power: str, deadline: float
) -> list[Record]:
    """Monitor one isolated launch, stopping the cell on the first failed guard."""
    if monotonic() >= deadline:
        raise TimeoutError("renewal deadline")
    admit(observe(), shutil.disk_usage(path).free)
    peak = 0
    peaks: dict[str, int] = {}
    with TemporaryDirectory(dir=path) as folder:
        base = Path(folder)
        command = [
            sys.executable,
            "-B",
            "-m",
            "scripts.benchmark_workflow",
            "--worker",
            folder,
            mode,
            str(repeat),
            key,
            str(perf_counter_ns()),
        ]
        child = subprocess.Popen(
            command,
            cwd=ROOT,
            start_new_session=True,
            env={"PATH": "/usr/bin:/bin", "HOME": folder, **THREADS},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        next_observation = 0.0
        try:
            while child.poll() is None:
                if monotonic() >= deadline:
                    raise TimeoutError("renewal deadline")
                if monotonic() >= next_observation:
                    admit(observe(), shutil.disk_usage(path).free)
                    if _power() != power:
                        raise ValueError("power changed")
                    next_observation = monotonic() + 1
                rss = _tree(child.pid)
                peak = max(peak, rss)
                if peak > 4 * GIB or _files(base, live=True) > GIB:
                    raise ValueError("worker resource budget")
                for directory in base.iterdir():
                    if not directory.name.startswith("run-"):
                        continue
                    marker = directory / "active"
                    try:
                        phase = marker.read_text()
                    except FileNotFoundError:
                        continue
                    peaks[phase] = max(peaks.get(phase, 0), rss)
                try:
                    child.wait(timeout=0.05)
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if child.poll() is None or _tree(child.pid):
                _stop(child)
        if child.returncode or monotonic() >= deadline or not peak:
            raise RuntimeError("incomplete renewal worker")
        records = []
        for call in range(WARMUPS + REPETITIONS if mode == "warm" else 1):
            row = json.loads((base / f"{call}.json").read_bytes())
            if row["pid"] != child.pid:
                raise ValueError("worker identity")
            row["launch_peak_bytes"] = peak
            for name, stats in row["phases"].items():
                stats["rss_bytes"] = max(
                    stats["rss_bytes"], peaks.get(f"run-{repeat + call}/{name}", 0)
                )
            phases = row["phases"]
            phases["run_inclusive"]["rss_bytes"] = max(
                phases[name]["rss_bytes"]
                for name in ("run_inclusive", "fit", "transformation", "inference", "evidence")
            )
            records.append(row)
        return records


def _plan(host: Host, path: Path) -> Record:
    """Freeze provenance and scope before admitting the first launch."""
    device = _probe("/bin/df", "-P", str(path)).splitlines()[-1].split()[0]
    info = plistlib.loads(
        subprocess.check_output(["/usr/sbin/diskutil", "info", "-plist", device], timeout=5)
    )
    git = ("/usr/bin/git", "-C", str(ROOT))
    if _probe(
        *git,
        "status",
        "--porcelain",
        "--",
        "scripts",
        "examples",
        "packages",
        "tests/fixtures",
        "uv.lock",
    ):
        raise ValueError("uncommitted source")
    return dict(
        protocol="renewal-source/1",
        attempt=uuid.uuid4().hex,
        revision=_probe(*git, "rev-parse", "HEAD"),
        lock=_sha(ROOT / "uv.lock"),
        script=_sha(Path(__file__)),
        counters_source=_sha(ROOT / "examples/capacity_profiles.py"),
        oracle=_sha(GOLDEN),
        host=asdict(host),
        filesystem=info["FilesystemType"],
        power=_power(),
        native_threads=THREADS,
        workload="renewal 1500 x 1, fixed logistic, seed 43, model random_state 42",
        warmups=WARMUPS,
        measured=REPETITIONS,
        order=["cold", "warm"],
        scope="Source only. No paired comparison or capacity qualification.",
        missing=[
            "candidate",
            "wide and sparse panels",
            "repeated keys",
            "business pairs",
            "clusters",
            "meters",
            "search",
            "standalone report-only run",
            "worker pickup and recovery",
        ],
        counters="Worker CPU, sampled process-group RSS at 50 ms waits plus worker at phase exit. Storage and threads at exit. Run includes instrumented subcalls. Cached run checks saved predictions.",
    )


def preflight(path: Path) -> Host:
    """Record the host and check admission before launching a measured process."""
    host = observe()
    _save(path / "host.json", asdict(host))
    admit(host, shutil.disk_usage(path).free)
    return host


def measure(path: Path) -> Record:
    """Run both source modes in a new directory. Raise and retain a hold on failure."""
    path = path.resolve()
    path.mkdir(mode=0o700)
    samples: list[Record] = []
    try:
        host = preflight(path)
        plan = _plan(host, path)
        _save(path / "requested.json", plan)
        key = digest(plan)
        for mode in ("cold", "warm"):
            deadline = monotonic() + 600
            for i in range(WARMUPS + REPETITIONS if mode == "cold" else 1):
                samples.extend(_launch(path, mode, i, key, plan["power"], deadline))
        admit(observe(), shutil.disk_usage(path).free)
        end = _plan(observe(), path)
        if any(value != end[k] for k, value in plan.items() if k not in ("attempt", "host")):
            raise ValueError("environment changed")
        publish(path, plan, samples)
        return readback(path, key)
    except BaseException as error:
        _save(
            path / "hold.json",
            dict(
                reason=str(error)
                if type(error) in (ValueError, TimeoutError, RuntimeError)
                else type(error).__name__,
                collected=len(samples),
                capacity="unqualified",
            ),
        )
        _save(path / "partial.json", samples)
        raise


# Ordered scale steps. Missing cells stay explicit even when comparing a smaller pilot.
MATRIX = {
    "renewal-1500x1": (
        "validation",
        "freeze",
        "transformation",
        "fit",
        "inference",
        "evidence",
        "render",
        "manifest",
        "readback",
    ),
    **{
        f"{kind}-{size}": ("fit", "inference", "evidence")
        for size in ("15000x20", "150000x100")
        for kind in ("mixed", "sparse", "repeated")
    },
    **{f"pairs-{n}": ("validation", "evidence") for n in (6, 1000)},
    **{f"clusters-{n}": ("fit", "inference", "evidence") for n in (2, 10)},
    **{
        f"meters-{size}-h{lead}": ("fit", "inference", "evidence")
        for size in ("3x1008", "30x4032")
        for lead in (24, 168)
    },
    "search-nine": ("search", "fit"),
    "score": ("fresh_score", "cached_score"),
    "report-only": ("render", "manifest", "readback"),
    "worker": ("pickup", "recovery"),
}
_EXTRA = {"projection", "search", "fresh_score", "cached_score", "pickup", "recovery"}


def _integer(value: object, minimum: int = 0) -> bool:
    return type(value) is int and minimum <= value < 2**63


def _fingerprint(value: object, length: int = 64) -> bool:
    return (
        type(value) is str and len(value) == length and re.fullmatch("[0-9a-f]+", value) is not None
    )


def _validate_matrix(plan: Record) -> None:
    if (
        set(plan) != {"protocol", "seed", "old", "new", "platform", "cells"}
        or plan["protocol"] != "workflow-pairs/1"
        or not _integer(plan["seed"])
        or not all(_fingerprint(plan[key], 40) for key in ("old", "new"))
        or plan["old"] == plan["new"]
    ):
        raise ValueError("Expected a pinned pair of revisions.")
    platform = plan["platform"]
    names = {"cpu", "system", "architecture", "python", "power", "filesystem"}
    if (
        set(platform) != names | {"memory_bytes", "cores", "lock", "native_threads"}
        or any(type(platform[key]) is not str or not platform[key].strip() for key in names)
        or not _integer(platform["memory_bytes"], 1)
        or not _integer(platform["cores"], 1)
        or not _fingerprint(platform["lock"])
        or platform["native_threads"] != THREADS
    ):
        raise ValueError("Incomplete benchmark platform.")
    cells = plan["cells"]
    if type(cells) is not dict or not cells or not set(cells) <= set(MATRIX):
        raise ValueError("Unknown or empty comparison matrix.")
    for name, cell in cells.items():
        if (
            set(cell) != {"identity", "old", "new"}
            or set(cell["identity"]) != set(IDENTITY)
            or not all(_fingerprint(value) for value in cell["identity"].values())
        ):
            raise ValueError("Incomplete fixture identity.")
        for side in ("old", "new"):
            work = cell[side]
            if (
                type(work) is not list
                or len(work) != len(set(work))
                or not set(work) <= set(phases("warm")) | _EXTRA
            ):
                raise ValueError("Invalid phase plan.")
        if (
            not cell["old"]
            or not set(cell["old"]) <= set(cell["new"])
            or not set(MATRIX[name]) <= set(cell["new"])
        ):
            raise ValueError("No equivalent work or mandatory candidate phase missing.")
        smaller = (
            name.replace("150000x100", "15000x20")
            .replace("30x4032", "3x1008")
            .replace("pairs-1000", "pairs-6")
            .replace("clusters-10", "clusters-2")
        )
        if smaller not in cells or ("15000x20" in name and "renewal-1500x1" not in cells):
            raise ValueError("Measure the smaller workload first.")


def paired_order(plan: Record) -> Iterator[tuple[str, str, int, str]]:
    """Precommit the within-pair order, alternating the first revision on each repetition."""
    _validate_matrix(plan)
    for cell in MATRIX:
        if cell not in plan["cells"]:
            continue
        for mode in ("cold", "warm"):
            first = int(digest([plan["seed"], cell, mode]), 16) % 2
            for repeat in range(WARMUPS + REPETITIONS):
                for side in ("old", "new") if (repeat + first) % 2 == 0 else ("new", "old"):
                    yield cell, mode, repeat, side


def _admit_pair(row: Record, total_memory: int) -> None:
    fields = (
        "wall_ns",
        "rss_bytes",
        "temporary_bytes",
        "compute_threads",
        "available_bytes",
        "scratch_bytes",
        "required_bytes",
    )
    if (
        row["integrity"] is not True
        or not all(_integer(row[name]) for name in fields)
        or not 0 < row["wall_ns"] <= 600 * 10**9
        or not 0 < row["rss_bytes"] <= 4 * GIB
        or row["temporary_bytes"] > GIB
        or row["compute_threads"] != 1
        or not total_memory <= 4 * row["available_bytes"] <= 4 * total_memory
        or not 0 < row["required_bytes"] <= row["scratch_bytes"]
        or row["scratch_bytes"] < 2 * GIB
    ):
        raise ValueError("Integrity or resource budget failed. Stop this workload.")
    for counters in row["phases"].values():
        if (
            set(counters) != set(COUNTERS)
            or not all(_integer(value) for value in counters.values())
            or not counters["threads"]
            or not counters["rss_bytes"]
            or not counters["wall_ns"]
            or any(
                counters[name] > row[name] for name in ("wall_ns", "rss_bytes", "temporary_bytes")
            )
        ):
            raise ValueError("Incomplete or inconsistent phase measurements.")


def _contrast(old: list[int], new: list[int]) -> Record:
    """Preserve absolute differences if a ratio would divide by zero."""
    result: Record = dict(old=None, new=_stats(new), paired_delta=None, paired_ratio=None)
    if old:
        result["old"] = _stats(old)
        result["paired_delta"] = _stats([y - x for x, y in zip(old, new, strict=True)])
        if all(old):
            ratios = [y / x for x, y in zip(old, new, strict=True)]
            center = median(ratios)
            result["paired_ratio"] = dict(
                n=len(old),
                p50=center,
                p95=sorted(ratios)[math.ceil(0.95 * len(old)) - 1],
                mad=median(abs(r - center) for r in ratios),
            )
    return result


def _investigate(key: str, stats: Record, old: list[int], new: list[int]) -> bool:
    if not old:
        return False
    if key in ("wall_ns", "cpu_ns"):
        return (
            stats["new"]["p50"] * 100 > stats["old"]["p50"] * 115
            or stats["new"]["p95"] * 100 > stats["old"]["p95"] * 125
            or bool(stats["paired_ratio"] and stats["paired_ratio"]["p50"] > 1.15)
        )
    if key in ("rss_bytes", "temporary_bytes", "output_bytes"):
        return (
            max(new) * 100 > max(old) * 120
            or any(stats["new"][q] * 100 > stats["old"][q] * 120 for q in ("p50", "p95"))
            or bool(stats["paired_ratio"] and stats["paired_ratio"]["p50"] > 1.20)
        )
    return False


def compare(plan: Record, records: Iterable[Record], expected_digest: str) -> Record:
    """Check independently pinned paired observations without launching any work.

    Consume records in paired_order. A hard failure aborts the stream immediately.
    Threshold alerts require investigation. Neither a partial matrix nor a clean
    comparison establishes production limits.
    """
    try:
        if digest(plan) != expected_digest:
            raise ValueError("Plan changed.")
        return _compare(json.loads(json.dumps(plan)), iter(records), expected_digest)
    except (TypeError, KeyError, AttributeError, StopIteration, OverflowError):
        raise ValueError("Invalid or incomplete paired observations.") from None


def _compare(plan: Record, rows: Iterator[Record], key: str) -> Record:
    from itertools import groupby

    platform = plan["platform"]
    stamp = digest(platform)
    result: Record = {}
    alerts: list[str] = []
    launches: set[int] = set()
    for (name, mode), slots in groupby(paired_order(plan), lambda entry: entry[:2]):
        config = plan["cells"][name]
        group: dict[str, list[Metrics]] = {"old": [], "new": []}
        warm: dict[str, int] = {}
        for _, _, repeat, side in slots:
            row = next(rows)
            required = (["startup"] if mode == "cold" else []) + config[side]
            if (
                row["attempt"] != key
                or row["platform"] != stamp
                or row["revision"] != plan[side]
                or row["identity"] != config["identity"]
                or (row["cell"], row["mode"], row["side"]) != (name, mode, side)
                or not _integer(row["repeat"])
                or row["repeat"] != repeat
                or not _integer(row["call"])
                or row["call"] != (repeat if mode == "warm" else 0)
                or not _integer(row["pid"], 1)
                or set(row["phases"]) != set(required)
            ):
                raise ValueError("Changed identity, phase coverage or pair order.")
            _admit_pair(row, platform["memory_bytes"])
            pid = row["pid"]
            if mode == "cold" or repeat == 0:
                if pid in launches:
                    raise ValueError("Ambiguous subprocess identity.")
                launches.add(pid)
                warm[side] = pid
            elif pid != warm[side]:
                raise ValueError("Lost warm process.")
            if repeat >= WARMUPS:
                group[side].append({phase: dict(values) for phase, values in row["phases"].items()})
        report: Record = {}
        for phase in group["new"][0]:
            summary = {}
            for counter in COUNTERS:
                old = [sample[phase][counter] for sample in group["old"] if phase in sample]
                new = [sample[phase][counter] for sample in group["new"]]
                stats = _contrast(old, new)
                summary[counter] = stats
                if _investigate(counter, stats, old, new):
                    alerts.append(f"{name}/{mode}/{phase}/{counter}")
            report[phase] = summary
        result.setdefault(name, {})[mode] = report
    sentinel = object()
    if next(rows, sentinel) is not sentinel:
        raise ValueError("Unexpected observations after the last pair.")
    missing = [name for name in MATRIX if name not in result]
    return dict(
        attempt=key,
        platform=stamp,
        cells=result,
        missing=missing,
        alerts=alerts,
        status="investigate" if alerts else "partial" if missing else "measured",
        capacity="unqualified",
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        _, _, where, kind, index, identity, started = sys.argv
        _worker(Path(where), kind, int(index), identity, int(started))
    else:
        (where,) = sys.argv[1:]
        try:
            measure(Path(where))
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as error:
            raise SystemExit(
                "Renewal held. Check the destination and host, then retry in a fresh directory."
            ) from error
        print("Source observations verified. Capacity remains unqualified.")
