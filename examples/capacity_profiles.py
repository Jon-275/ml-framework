"""Declare synthetic capacity trials and inspect this host without starting a trial."""

import json
import os
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from math import isfinite

from examples.scale_comparison import CAPACITY_SIZES

SIZES = CAPACITY_SIZES
SEED = 7
PERIODS = {"gtm": 10, "finance": 20}
WIDTHS = (4, 32)
BATCH_ROWS = 4096
MAX_SECONDS = 60
MAX_PEAK_MIB = 1536
type Trial = tuple[int, int, str, int, str]
type Row = tuple[int, int, int, int, *tuple[int | None, ...]]


def trials(study: str) -> Iterator[Trial]:
    """Order by repeat, rows, workload, numeric feature count and execution mode."""
    for repeat in (1, 2, 3):
        reverse = repeat % 2 == 0
        if study == "storage":
            modes = ("csv", "sqlite", "duckdb", "parquet")
            for rows in SIZES:
                for name in PERIODS:
                    for width in WIDTHS:
                        for mode in modes[::-1] if reverse else modes:
                            yield repeat, rows, name, width, mode
        elif study == "stages":
            for rows in SIZES:
                yield repeat, rows, "repeated", 1, "serial"
                for name in PERIODS:
                    for width in WIDTHS[::-1] if reverse else WIDTHS:
                        yield repeat, rows, name, width, "serial"
        elif study == "alternatives":
            for name, width in (("gtm", 32), ("repeated", 1)):
                for mode in ("bounded", "serial") if reverse else ("serial", "bounded"):
                    yield repeat, SIZES[-1], name, width, mode
        elif study == "recovery":
            for mode in ("interrupted", "clean") if reverse else ("clean", "interrupted"):
                yield repeat, 17379, "binary", 3, mode
        else:
            raise ValueError("unknown capacity study")


def training_rows(name: str, rows: int, width: int) -> Iterator[Row]:
    """Emit ordered key, period, unit, target and features with shared narrow prefixes."""
    if name not in PERIODS or rows not in SIZES or width not in WIDTHS:
        raise ValueError("undeclared training profile")
    units = rows // PERIODS[name]
    for key in range(rows):
        period, unit = divmod(key, units)
        signal = (unit * 37 + period * 11 + SEED) % 101
        residual = (key * 29 + SEED) % 41 - 20
        target = int(signal + residual >= 65) if name == "gtm" else 100 * (signal - 50) + residual
        features = tuple(
            None if (key + j) % 20 == 0 else (signal + j * (unit + SEED) + j * j * period) % 101
            for j in range(width)
        )
        yield (key, period, unit, target, *features)


@dataclass(frozen=True)
class Recovery:
    """Verified recovery evidence with distinct original and reopened receipt digests."""

    source: str
    digest: str
    prediction: str
    inventory: str
    occurrence: str
    original: str
    restored: str
    elapsed_ms: float
    queue_ms: float
    wait_ms: float
    restore_ms: float
    writer_retries: int
    calls: int
    receipts: int


@dataclass(frozen=True)
class Host:
    """Machine identity and a point-in-time resource check for one private trial."""

    cpu: str
    macos: str
    architecture: str
    python: str
    cores: int
    memory_gib: float
    available_gib: float
    disk_gib: float
    load: float
    pressure: int

    def holds(self) -> list[str]:
        """Name every condition that prevents starting another worker."""
        reasons = []
        if (
            self.cpu != "Apple M5 Pro"
            or self.macos != "26.7.3"
            or self.architecture != "arm64"
            or self.python != "3.12.16"
            or self.cores != 15
            or self.memory_gib != 24
        ):
            reasons.append("different host or runtime")
        if not isfinite(self.available_gib) or self.available_gib < 4:
            reasons.append("memory headroom")
        if not isfinite(self.disk_gib) or self.disk_gib < 8:
            reasons.append("disk headroom")
        if not 0 <= self.load <= 12:
            reasons.append("one-minute load")
        if self.pressure != 1:
            reasons.append("memory pressure")
        return reasons


def available_memory(stats: str) -> float:
    """Estimate GiB from macOS free and inactive pages, excluding other categories."""

    def read(pattern: str) -> int:
        """Require a single observed page count or size."""
        (value,) = re.findall(pattern, stats, re.MULTILINE)
        return int(value)

    size = read(r"page size of (\d+) bytes")
    free = read(r"^Pages free:\s+(\d+)\.$")
    inactive = read(r"^Pages inactive:\s+(\d+)\.$")
    return size * (free + inactive) / 2**30


def observe() -> Host:
    """Read only local, non-identifying resource counters and system versions."""
    keys = (
        "machdep.cpu.brand_string",
        "hw.logicalcpu",
        "hw.memsize",
        "kern.memorystatus_vm_pressure_level",
    )
    cpu, cores, memory, pressure = subprocess.check_output(
        ["/usr/sbin/sysctl", "-n", *keys], text=True, timeout=5
    ).splitlines()
    stats = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=5)
    return Host(
        cpu,
        platform.mac_ver()[0],
        platform.machine(),
        platform.python_version(),
        int(cores),
        int(memory) / 2**30,
        available_memory(stats),
        shutil.disk_usage(".").free / 2**30,
        os.getloadavg()[0],
        int(pressure),
    )


def main(args: list[str]) -> int:
    """Show the proposed order and admission check without timing or launching jobs."""
    try:
        (study,) = args
        order = list(trials(study))
        host = observe()
    except (ValueError, OSError, subprocess.SubprocessError):
        print("Check study name and macOS resource counters.", file=sys.stderr)
        return 2
    print(json.dumps({"host": asdict(host), "holds": host.holds(), "trials": order}))
    return 2 if host.holds() else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
