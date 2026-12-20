"""Run the predeclared stage measurements in private child processes."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import resource
import subprocess
import sys
import warnings
from contextlib import closing
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from ml_adapters.duckdb_store import connect_duckdb
from ml_contracts import canonical_digest
from ml_contracts.sqlite import connect_sqlite

from examples.capacity_alternatives import bounded_signature, chunked_csv
from examples.capacity_profiles import (
    MAX_PEAK_MIB,
    MAX_SECONDS,
    PERIODS,
    SEED,
    Recovery,
    observe,
    training_rows,
    trials,
)
from examples.capacity_summary import serial_pins
from examples.scale_comparison import inputs, save, signature

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass(frozen=True)
class Sample:
    """One process observation including full input and output fingerprints."""

    source: str
    digest: str
    input_bytes: int
    output_bytes: int
    evaluated: int
    loss: float | None
    fixture_ms: float
    intake_ms: float | None
    fit_ms: float | None
    score_ms: float
    aggregate_ms: float
    store_ms: float
    retry_ms: float
    stages_ms: float
    retries: int = 1


def intake(path: Path, rows: int, width: int, mode: str = "serial") -> NDArray[np.float64]:
    """Load the full synthetic CSV in order and reject any lost or repeated key."""
    import pandas as pd

    if mode == "bounded":
        data = chunked_csv(path, rows, width)
    else:
        frame = pd.read_csv(path, header=None, dtype="float64")
        data = np.ascontiguousarray(frame.to_numpy(), dtype=np.float64)
    if data.shape != (rows, width + 4) or not np.array_equal(data[:, 0], np.arange(rows)):
        raise ValueError("input roster")
    return data


def fit(name: str, data: NDArray[np.float64]) -> Any:
    """Fit imputation, scaling and estimator on earlier periods only."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    estimator = (
        LogisticRegression(C=1, solver="lbfgs", max_iter=500, random_state=SEED)
        if name == "gtm"
        else Ridge(alpha=1, solver="cholesky")
    )
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)
    train = data[: len(data) * 4 // 5]
    if train[-1, 1] != PERIODS[name] * 4 // 5 - 1:
        raise ValueError("training period")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return model.fit(train[:, 4:], train[:, 3])


def score(name: str, model: Any, data: NDArray[np.float64]) -> NDArray[np.float64]:
    """Predict the last fifth of the panel without keys, period or labels."""
    features = data[len(data) * 4 // 5 :, 4:]
    values = model.predict_proba(features)[:, 1] if name == "gtm" else model.predict(features)
    return np.asarray(values, dtype=np.float64)


def summarize(
    name: str, data: NDArray[np.float64], predictions: NDArray[np.float64]
) -> tuple[str, float]:
    """Bind every evaluation key and score, aggregate loss and GTM rank."""
    later = data[len(data) * 4 // 5 :]
    if predictions.shape != (len(later),) or not np.isfinite(predictions).all():
        raise ValueError("invalid predictions")
    keys = later[:, 0].astype(np.int64)
    error = predictions - later[:, 3]
    order = []
    if name == "gtm":
        if np.any((predictions < 0) | (predictions > 1)):
            raise ValueError("invalid probability")
        order = keys[np.lexsort((keys, -predictions))].tolist()
        loss = float(np.mean(error**2))
    else:
        loss = float(np.mean(np.abs(error)))
    if not math.isfinite(loss):
        raise ValueError("invalid loss")
    return canonical_digest([keys.tolist(), predictions.tolist(), order, loss]), loss


def retry(path: Path, digest: str) -> None:
    """Reuse a committed receipt only if every byte matches the trial output."""
    if path.read_bytes() != digest.encode():
        raise ValueError("receipt mismatch")


def _ms(end: int, start: int) -> float:
    """Convert elapsed nanoseconds to milliseconds."""
    return (end - start) / 1e6


def measure(root: Path, rows: int, name: str, width: int, mode: str = "serial") -> Sample:
    """Time one trial. Keep library import costs in process wall time."""
    if name != "repeated":
        import pandas
        import sklearn.impute
        import sklearn.linear_model
        import sklearn.pipeline
        import sklearn.preprocessing

        # Import both libraries before timing the first file read or fit.
        if not pandas.__version__ or not sklearn.__version__:
            raise ValueError("unknown library version")
    receipt = root / "receipt"
    started = perf_counter_ns()
    if name == "repeated":
        panel, features, labels = inputs(rows)
        raw = panel.model_dump_json().encode() + json.dumps([features, labels]).encode()
        size = len(raw)
        source = hashlib.sha256(raw).hexdigest()
        del raw
        prepared = fitted = perf_counter_ns()
        if mode == "bounded":
            digest, scored = bounded_signature(root / "rank.sqlite", panel, features, labels)
        else:
            digest, scored = signature(panel, features, labels, "serial")
        evaluated, loss, intake_ms, fit_ms = rows, None, None, None
    else:
        path = root / "input.csv"
        with path.open("x", newline="") as stream:
            csv.writer(stream).writerows(training_rows(name, rows, width))
        size = path.stat().st_size
        with path.open("rb") as stream_in:
            source = hashlib.file_digest(stream_in, "sha256").hexdigest()
        prepared = perf_counter_ns()
        data = intake(path, rows, width, mode)
        ingested = perf_counter_ns()
        model = fit(name, data)
        fitted = perf_counter_ns()
        predictions = score(name, model, data)
        scored = perf_counter_ns()
        digest, loss = summarize(name, data, predictions)
        evaluated = len(predictions)
        intake_ms, fit_ms = _ms(ingested, prepared), _ms(fitted, ingested)
    combined = perf_counter_ns()
    save(receipt, digest)
    stored = perf_counter_ns()
    retry(receipt, digest)
    end = perf_counter_ns()
    return Sample(
        source,
        digest,
        size,
        receipt.stat().st_size,
        evaluated,
        loss,
        _ms(prepared, started),
        intake_ms,
        fit_ms,
        _ms(scored, fitted),
        _ms(combined, scored),
        _ms(stored, combined),
        _ms(end, stored),
        _ms(end, started),
    )


@dataclass(frozen=True)
class StorageSample:
    """Wall clocks include binding verification. OS counters cover this worker only."""

    source: str
    digest: str
    edges: int
    evaluated: int
    loss: float
    fixture_ms: float
    freeze_ms: float
    cold_ms: float
    warm_ms: float
    validate_ms: float
    fit_ms: float
    predict_ms: float
    compare_ms: float
    search_ms: float
    write_ms: float
    retry_ms: float
    cpu_ms: float
    durable_bytes: int
    scratch_bytes: int
    input_blocks: int
    output_blocks: int


def _materialize(root: Path, mode: str, frame: pd.DataFrame) -> None:
    """Persist indexed transactions, a local analytical relation or two immutable shards."""
    if mode == "csv":
        return
    if mode == "sqlite":
        with closing(connect_sqlite(root / "points.sqlite")) as db, db:
            frame.to_sql("points", db, index=False)
            db.execute("CREATE UNIQUE INDEX by_key ON points(k0)")
    elif mode == "duckdb":
        with connect_duckdb(root / "points.duckdb") as duck:
            duck.register("staged", frame)
            duck.execute("CREATE TABLE points AS SELECT * FROM staged")
    elif mode == "parquet":
        for i in range(2):
            frame.iloc[i::2].to_parquet(root / f"{i}.parquet", index=False)
    else:
        raise ValueError("unknown storage")


def verified_read(root: Path, mode: str, source: str) -> NDArray[np.float64]:
    """Match a pinned CSV before and after reading a full derived representation."""
    original = (root / "source.csv").read_bytes()
    if hashlib.sha256(original).hexdigest() != source:
        raise ValueError("source revision")
    expected = pd.read_csv(io.BytesIO(original), dtype="float64")
    if mode == "csv":
        frame = expected
    elif mode == "sqlite":
        with closing(connect_sqlite(root / "points.sqlite", read_only=True)) as db:
            frame = pd.read_sql_query("SELECT * FROM points ORDER BY k0", db)
    elif mode == "duckdb":
        with connect_duckdb(root / "points.duckdb", read_only=True) as db:
            frame = db.execute("SELECT * FROM points ORDER BY k0").fetchdf()
    elif mode == "parquet":
        frame = pd.concat(pd.read_parquet(root / f"{i}.parquet") for i in range(2)).sort_values(
            "k0"
        )
    else:
        raise ValueError("unknown storage")
    if (
        not frame.reset_index(drop=True).equals(expected)
        or (root / "source.csv").read_bytes() != original
    ):
        raise ValueError("derived data or revision changed")
    return np.ascontiguousarray(frame.to_numpy(), dtype=np.float64)


def storage_sample(root: Path, rows: int, name: str, width: int, mode: str) -> StorageSample:
    """Measure one isolated synthetic source, verified fit and indexed eligibility workload."""
    start = perf_counter_ns()
    csv_path = root / "source.csv"
    with csv_path.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(f"k{n}" for n in range(width + 4))
        writer.writerows(training_rows(name, rows, width))
    pin = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    prepared = perf_counter_ns()
    _materialize(root, mode, pd.read_csv(csv_path, dtype="float64"))
    frozen = perf_counter_ns()
    data = verified_read(root, mode, pin)
    cold = perf_counter_ns()
    warm = verified_read(root, mode, pin)
    fetched = perf_counter_ns()
    if (
        not np.array_equal(data, warm, equal_nan=True)
        or data.shape != (rows, width + 4)
        or not np.array_equal(data[:, 0], np.arange(rows))
    ):
        raise ValueError("cache mismatch")
    del warm
    validated = perf_counter_ns()
    model = fit(name, data)
    fitted = perf_counter_ns()
    predictions = score(name, model, data)
    predicted = perf_counter_ns()
    digest, loss = summarize(name, data, predictions)
    compared = perf_counter_ns()
    # Ten disjoint regional pools. The 100-seller rule never uses realized labels.
    pools = {j: tuple(range(j, 100, 10)) for j in range(10)}
    units = data[-len(predictions) :, 2].astype(int)
    edges = sum(len(pools[int(x) % 10]) for x in units)
    if edges != 10 * len(predictions):
        raise ValueError("eligibility accounting")
    searched = perf_counter_ns()
    receipt = root / "receipt"
    save(receipt, digest)
    written = perf_counter_ns()
    retry(receipt, digest)
    end = perf_counter_ns()
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return StorageSample(
        pin,
        digest,
        edges,
        len(predictions),
        loss,
        _ms(prepared, start),
        _ms(frozen, prepared),
        _ms(cold, frozen),
        _ms(fetched, cold),
        _ms(validated, fetched),
        _ms(fitted, validated),
        _ms(predicted, fitted),
        _ms(compared, predicted),
        _ms(searched, compared),
        _ms(written, searched),
        _ms(end, written),
        (usage.ru_utime + usage.ru_stime) * 1000,
        sum(p.stat().st_size for p in root.iterdir() if p.is_file()),
        data.nbytes + predictions.nbytes,
        usage.ru_inblock,
        usage.ru_oublock,
    )


def worker() -> None:
    """Report one sample. The parent owns cleanup even after a timeout."""
    rows, name, width, mode, repeat, root = sys.argv[1:]
    sample: Sample | Recovery | StorageSample
    if mode in ("csv", "sqlite", "duckdb", "parquet"):
        sample = storage_sample(Path(root), int(rows), name, int(width), mode)
    elif name == "binary":
        from examples.recovery_profile import profile

        sample = profile(Path(root), int(rows), int(repeat), int(mode == "interrupted"))
    else:
        sample = measure(Path(root), int(rows), name, int(width), mode)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak = rss / (1048576 if sys.platform == "darwin" else 1024)
    print(json.dumps({**asdict(sample), "peak_mib": peak}, allow_nan=False))


def run(destination: Path, study: str = "stages") -> None:
    """Append launch and parity failures to a new CSV and stop at the first problem."""
    if study not in ("stages", "alternatives", "recovery", "storage"):
        raise ValueError("unknown capacity study")
    schema = StorageSample if study == "storage" else Recovery if study == "recovery" else Sample
    header = [
        "repeat",
        "rows",
        "name",
        "width",
        "mode",
        "status",
        "available_gib",
        "disk_gib",
        "load",
        "pressure",
        "wall_ms",
        "peak_mib",
        *(field.name for field in fields(schema)),
    ]
    reference = serial_pins() if study == "alternatives" else {}
    if study == "alternatives" and any(
        (rows, name, width) not in reference for _, rows, name, width, _ in trials(study)
    ):
        raise ValueError("missing reference trial")
    with destination.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        for repeat, rows, name, width, mode in trials(study):
            record: dict[str, Any] = dict(
                repeat=repeat, rows=rows, name=name, width=width, mode=mode
            )
            try:
                host = observe()
                record.update(
                    available_gib=host.available_gib,
                    disk_gib=host.disk_gib,
                    load=host.load,
                    pressure=host.pressure,
                )
                if host.holds():
                    raise RuntimeError(", ".join(host.holds()))
                command = [
                    sys.executable,
                    "-B",
                    "-c",
                    "from examples.capacity_stages import worker; worker()",
                    str(rows),
                    name,
                    str(width),
                    mode,
                    str(repeat),
                ]
                with TemporaryDirectory(dir=".") as root:
                    started = perf_counter_ns()
                    process = subprocess.run(
                        [*command, root],
                        check=True,
                        stdout=subprocess.PIPE,
                        text=True,
                        timeout=MAX_SECONDS,
                        env={
                            "PATH": "/usr/bin:/bin",
                            "OMP_NUM_THREADS": "1",
                            "OPENBLAS_NUM_THREADS": "1",
                            "VECLIB_MAXIMUM_THREADS": "1",
                            "MKL_NUM_THREADS": "1",
                        },
                    )
                    record["wall_ms"] = _ms(perf_counter_ns(), started)
                output = json.loads(process.stdout)
                peak = output.pop("peak_mib")
                sample = schema(**output)
                record.update(asdict(sample), peak_mib=peak)
                if not 0 < peak <= MAX_PEAK_MIB or observe().pressure != 1:
                    raise RuntimeError("memory limit")
                key = rows, name, width
                binding = sample.source, sample.digest
                if reference.setdefault(key, binding) != binding:
                    raise ValueError("mismatched trial")
                record["status"] = "ok"
            except (
                ValueError,
                TypeError,
                KeyError,
                RuntimeError,
                OSError,
                subprocess.SubprocessError,
            ) as exc:
                record["status"] = type(exc).__name__
                raise
            finally:
                writer.writerow(record)
                stream.flush()
                os.fsync(stream.fileno())


if __name__ == "__main__":
    run(Path(sys.argv[1]), *sys.argv[2:])
