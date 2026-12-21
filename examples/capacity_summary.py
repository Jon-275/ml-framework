"""Reconcile every ordered capacity sample before reporting the three repetitions."""

import csv
import io
import math
import re
import sys
from pathlib import Path
from statistics import median

from examples.capacity_profiles import MAX_PEAK_MIB, MAX_SECONDS, trials

STAGES = ("fixture_ms", "intake_ms", "fit_ms", "score_ms", "aggregate_ms", "store_ms", "retry_ms")
MEASURES = (*STAGES, "stages_ms", "wall_ms", "peak_mib")


def _positive(value: str) -> float:
    """Refuse nonfinite, zero and negative measurements."""
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError("invalid observation")
    return number


def reference_trials(records: list[dict[str, str]]) -> dict[tuple[int, str, int], tuple[str, str]]:
    """Require the complete, reconciled serial record before using any prior identity."""
    summary(records)
    return {
        (int(pin["rows"]), pin["name"], int(pin["width"])): (pin["source"], pin["digest"])
        for pin in records
    }


def serial_pins() -> dict[tuple[int, str, int], tuple[str, str]]:
    """Load the retained N12b input and output digests from the same checkout."""
    source = Path(__file__).resolve().parents[1] / "engineering/roadmap/enhancements/stages.csv"
    with source.open() as stream:
        return reference_trials(list(csv.DictReader(stream)))


def storage_summary(records: list[dict[str, str]]) -> str:
    """Require matched source, outcome, population and eligibility before comparing stores."""
    clocks = (
        "fixture_ms",
        "freeze_ms",
        "cold_ms",
        "warm_ms",
        "validate_ms",
        "fit_ms",
        "predict_ms",
        "compare_ms",
        "search_ms",
        "write_ms",
        "retry_ms",
    )
    measures = (
        *clocks,
        "wall_ms",
        "cpu_ms",
        "peak_mib",
        "durable_bytes",
        "scratch_bytes",
        "input_blocks",
        "output_blocks",
    )
    controls: dict[tuple[int, str, int], tuple[str, str, float]] = {}
    groups: dict[tuple[int, str, int, str], list[dict[str, str]]] = {}
    for trial, r in zip(trials("storage"), records, strict=True):
        _, rows, name, width, mode = trial
        if (
            (int(r["repeat"]), int(r["rows"]), r["name"], int(r["width"]), r["mode"]) != trial
            or r["status"] != "ok"
            or r["pressure"] != "1"
            or int(r["evaluated"]) != rows // 5
            or int(r["edges"]) != 10 * (rows // 5)
            or not math.isfinite(float(r["loss"]))
            or float(r["loss"]) < 0
            or (name == "gtm" and float(r["loss"]) > 1)
            or any(not re.fullmatch("[a-f0-9]{64}", r[k]) for k in ("source", "digest"))
            or any(int(r[k]) < 0 for k in ("input_blocks", "output_blocks"))
            or any(int(r[k]) <= 0 for k in ("durable_bytes", "scratch_bytes"))
        ):
            raise ValueError("invalid storage trial")
        if (
            _positive(r["available_gib"]) < 4
            or _positive(r["disk_gib"]) < 8
            or not 0 <= float(r["load"]) <= 12
            or _positive(r["peak_mib"]) > MAX_PEAK_MIB
            or not sum(_positive(r[k]) for k in clocks)
            <= _positive(r["wall_ms"])
            <= MAX_SECONDS * 1000
            or _positive(r["cpu_ms"]) > MAX_SECONDS * 1000 * 15
        ):
            raise ValueError("invalid storage measurements")
        identity = r["source"], r["digest"], float(r["loss"])
        if controls.setdefault((rows, name, width), identity) != identity:
            raise ValueError("storage methods disagree")
        groups.setdefault((rows, name, width, mode), []).append(r)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "rows",
            "name",
            "width",
            "mode",
            *(f"{k}_{stat}" for k in measures for stat in ("median", "min", "max")),
        ]
    )
    for profile, group in groups.items():
        values = [[float(r[k]) for r in group] for k in measures]
        writer.writerow([*profile, *(f(v) for v in values for f in (median, min, max))])
    return buf.getvalue()


def summary(records: list[dict[str, str]], study: str = "stages") -> str:
    """Check order, receipt parity, stage accounting and resource limits before grouping."""
    if study == "storage":
        return storage_summary(records)
    if study not in ("stages", "alternatives"):
        raise ValueError("unknown study")
    paired = study == "alternatives"
    pins = serial_pins() if paired else {}
    groups: dict[tuple[int, str, int, str], list[dict[str, str]]] = {}
    for trial, record in zip(trials(study), records, strict=True):
        repeat, rows, name, width, mode = trial
        repeated = name == "repeated"
        expected = {
            "repeat": str(repeat),
            "rows": str(rows),
            "name": name,
            "width": str(width),
            "mode": mode,
            "status": "ok",
            "pressure": "1",
            "retries": "1",
            "output_bytes": "64",
            "evaluated": str(rows if repeated else rows // 5),
        }
        if any(record[field] != value for field, value in expected.items()):
            raise ValueError("incomplete or unordered process evidence")
        if (
            _positive(record["available_gib"]) < 4
            or _positive(record["disk_gib"]) < 8
            or not 0 <= float(record["load"]) <= 12
            or _positive(record["peak_mib"]) > MAX_PEAK_MIB
            or _positive(record["wall_ms"]) > MAX_SECONDS * 1000
        ):
            raise ValueError("host limit")
        skipped = ("intake_ms", "fit_ms") if repeated else ()
        if any(record[key] for key in skipped):
            raise ValueError("unexpected training")
        total = sum(_positive(record[key]) for key in STAGES if key not in skipped)
        if not math.isclose(total, _positive(record["stages_ms"]), abs_tol=1e-6) or total > float(
            record["wall_ms"]
        ):
            raise ValueError("stage mismatch")
        if int(record["input_bytes"]) <= 0 or any(
            not re.fullmatch("[0-9a-f]{64}", record[key]) for key in ("source", "digest")
        ):
            raise ValueError("invalid identity")
        if repeated and record["loss"] or not repeated and not math.isfinite(float(record["loss"])):
            raise ValueError("invalid loss")
        if paired and pins[rows, name, width] != (record["source"], record["digest"]):
            raise ValueError("different input or result")
        group = groups.setdefault((rows, name, width, mode), [])
        if group and any(
            record[key] != group[0][key] for key in ("source", "digest", "input_bytes", "loss")
        ):
            raise ValueError("replay mismatch")
        group.append(record)
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(
        [
            "rows",
            "name",
            "width",
            *(["mode"] if paired else []),
            *(f"{key}_{stat}" for key in MEASURES for stat in ("median", "min", "max")),
        ]
    )
    for profile, group in groups.items():
        fields = []
        for key in MEASURES:
            values = [float(record[key]) for record in group if record[key]]
            fields.extend(
                [f"{fn(values):.4f}" for fn in (median, min, max)] if values else [""] * 3
            )
        writer.writerow([*(profile if paired else profile[:3]), *fields])
    return buffer.getvalue()


def recovery_summary(records: list[dict[str, str]]) -> str:
    """Reconcile the six ordered processes and report each median and full range."""
    measures = {
        "queue_ms": "Queue delay, ms",
        "wait_ms": "Writer wait, ms",
        "restore_ms": "Verified restore, ms",
        "elapsed_ms": "Workflow, ms",
        "wall_ms": "Process, ms",
        "peak_mib": "Peak RSS, MiB",
    }
    for case, row in zip(trials("recovery"), records, strict=True):
        repeat, size, name, width, mode = case
        retries = int(mode == "interrupted")
        expected = dict(
            repeat=str(repeat),
            rows=str(size),
            name=name,
            width=str(width),
            mode=mode,
            pressure="1",
            status="ok",
            calls=str(1 + retries),
            writer_retries=str(retries),
            receipts="1",
        )
        if any(row[key] != value for key, value in expected.items()):
            raise ValueError("incomplete recovery")
        if any(
            not re.fullmatch("[0-9a-f]{64}", row[key])
            for key in ("source", "digest", "prediction", "inventory", "original")
        ):
            raise ValueError("invalid digest")
        if (
            row["original"] != row["restored"]
            or not row["occurrence"]
            or any(
                row[key] != records[0][key]
                for key in ("source", "digest", "prediction", "inventory", "occurrence")
            )
        ):
            raise ValueError("inconsistent recovery identity")
        values = {key: _positive(row[key]) for key in measures}
        if (
            _positive(row["available_gib"]) < 4
            or _positive(row["disk_gib"]) < 8
            or not 0 <= float(row["load"]) <= 12
            or values["peak_mib"] > MAX_PEAK_MIB
            or not values["elapsed_ms"] < values["wall_ms"] <= MAX_SECONDS * 1000
            or values["queue_ms"] + values["wait_ms"] + values["restore_ms"] > values["elapsed_ms"]
        ):
            raise ValueError("invalid recovery measurements")
    lines = []
    for field, label in measures.items():
        line = [label]
        for mode in ("clean", "interrupted"):
            group = [float(row[field]) for row in records if row["mode"] == mode]
            line.append(f"{median(group):,.4f} ({min(group):,.4f}–{max(group):,.4f})")
        lines.append("| " + " | ".join(line) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    with Path(sys.argv[1]).open() as stream:
        records = list(csv.DictReader(stream))
        if sys.argv[2:] == ["recovery"]:
            print(recovery_summary(records))
        else:
            print(summary(records, *sys.argv[2:]), end="")
