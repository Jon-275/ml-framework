"""Check the source benchmark protocol without running a capacity experiment."""

import json
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from typing import Any
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st


def records() -> Iterator[dict[str, Any]]:
    """A known clock and deliberately slow warmups make percentile errors visible."""
    from scripts import benchmark_workflow as bench

    for mode in ("cold", "warm"):
        for i in range(22):
            value = 999 if i < 2 else i - 1
            launch = str(i + 1) if mode == "cold" else "23"
            phases = {}
            for name in bench.phases(mode):
                phases[name] = {k: value for k in bench.COUNTERS} | {"retries": 0, "warnings": 0}
            yield dict(
                attempt="a" * 64,
                mode=mode,
                repeat=i,
                launch=launch,
                pid=int(launch),
                call=i if mode == "warm" else 0,
                phases=phases,
                identity=dict.fromkeys(bench.IDENTITY, "b" * 64),
            )


def test_perf(tmp_path: Path) -> None:
    """Use real persisted renewal rows and independently controlled clock samples."""
    from scripts import benchmark_workflow as bench

    samples = list(records())
    report = bench.summarize(samples, "a" * 64)
    assert "startup" in report["cold"] and "startup" not in report["warm"]
    for mode in ("warm", "cold"):
        for phase in ("fit", "inference", "manifest", "readback"):
            for key in ("wall_ns", "cpu_ns", "rss_bytes", "output_bytes", "temporary_bytes"):
                assert report[mode][phase][key] == {"n": 20, "p50": 10.5, "p95": 19, "mad": 5}
    change: dict[str, Any]
    for change in (
        {"mode": "cold"},
        {"call": 0},
        {"attempt": "b" * 64},
        {"launch": "1"},
        {"pid": 1},
        {"identity": samples[-1]["identity"] | {"input": "f" * 64}},
        {"phases": {}},
    ):
        with pytest.raises(ValueError):
            bench.summarize([*samples[:-1], samples[-1] | change], "a" * 64)
    with pytest.raises(ValueError):
        bench.summarize(samples[:-1], "a" * 64)
    for value in (-1, float("nan"), float("inf"), True):
        with patch.dict(samples[0]["phases"]["fit"], wall_ns=value), pytest.raises(ValueError):
            bench.summarize(samples, "a" * 64)

    # Live, synthetic correctness smoke only. No admission to the timed series.
    work = tmp_path / "work"
    phases, identity = bench.renewal(work, perf_counter_ns())
    golden = json.loads((Path(__file__).parent / "fixtures/workflow/legacy.json").read_bytes())
    assert identity["input"] == golden["renewal"]["input"]
    assert set(phases) == set(bench.phases("cold"))
    assert phases["readback"]["output_bytes"] > 0
    manifest = json.loads((work / "export/manifest.json").read_bytes())
    from ml_delivery.runner import RunResult

    result = RunResult.model_validate_json((work / "run.json").read_bytes())
    # The entire prior export still verifies against itself after the active input changes.
    changed = result.model_copy(update={"logical_data_digest": "f" * 64})
    with pytest.raises(ValueError, match="stale"):
        bench.verify_export(work, manifest, changed)
    scores = work / "export/scores.csv"
    scores.write_bytes(scores.read_bytes().replace(b"0001", b"0000", 1))
    with pytest.raises(ValueError, match="stale"):
        bench.verify_export(work, manifest, result)


@settings(max_examples=12, deadline=None)
@given(st.lists(st.sampled_from(["partial", "swap", "retry", "corrupt"]), min_size=1, max_size=5))
def test_reopen(operations: list[str]) -> None:
    """A failed, stale or retried attempt never replaces the last verified series."""
    from scripts import benchmark_workflow as bench

    with TemporaryDirectory() as directory:
        root = Path(directory)
        old = root / "old"
        old.mkdir()
        rows = list(records())
        plan = {"source": "first"}
        key = bench.digest(plan)
        for row in rows:
            row["attempt"] = key
        bench.publish(old, plan, rows)
        expected = bench.readback(old, key)
        for i, operation in enumerate(operations):
            path = root / str(i)
            path.mkdir()
            if operation == "retry":
                with pytest.raises(FileExistsError):
                    bench.publish(old, plan, rows)
            elif operation == "swap":
                with pytest.raises(ValueError):
                    bench.publish(path, {"source": "other"}, rows)
            else:
                if operation == "corrupt":
                    bench.publish(path, plan, rows)
                (path / "samples.json").write_text("[]")
            with pytest.raises((OSError, ValueError)):
                bench.readback(path, key)
            assert bench.readback(old, key) == expected


def test_admission_and_hold(tmp_path: Path) -> None:
    """Enforce the 25% guard even when the legacy host check accepts 4 GiB."""
    from examples.capacity_profiles import Host
    from scripts import benchmark_workflow as bench

    host = Host("Apple M5 Pro", "26.7.3", "arm64", "3.12.16", 15, 24, 6, 200, 2, 1)
    from dataclasses import replace

    bench.admit(host, 2**32)
    for bad, disk in ((replace(host, available_gib=5.99), 2**32), (host, 1)):
        with pytest.raises(ValueError):
            bench.admit(bad, disk)
    path = tmp_path / "attempt"
    with patch.object(bench, "observe", side_effect=OSError("private")):
        with pytest.raises(OSError):
            bench.measure(path)
    assert "private" not in (path / "hold.json").read_text()
    assert not (path / "complete.json").exists()
    with pytest.raises(FileExistsError):
        bench.measure(path)


def test_worker_timeout_and_resource_failure(tmp_path: Path) -> None:
    """A private child must be reaped after either failure, with no accepted samples."""
    import subprocess
    import sys

    from examples.capacity_profiles import Host
    from scripts import benchmark_workflow as bench

    host = Host("Apple M5 Pro", "26.7.3", "arm64", "3.12.16", 15, 24, 8, 200, 2, 1)
    for problem in ("memory", "deadline"):
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
        )
        try:
            with (
                patch.object(bench, "observe", return_value=host),
                patch.object(bench, "_power", return_value="ac"),
                patch.object(
                    bench,
                    "monotonic",
                    side_effect=[1.0, 3.0 if problem == "deadline" else 1.0, 1.0, 1.0],
                ),
                patch.object(subprocess, "Popen", return_value=child),
                patch.object(
                    bench, "_tree", side_effect=[0] if problem == "deadline" else [5 * bench.GIB, 0]
                ),
                pytest.raises(TimeoutError if problem == "deadline" else ValueError),
            ):
                bench._launch(tmp_path, "cold", 0, "key", "ac", 2.0)
            assert child.poll() is not None
            assert not list(tmp_path.iterdir())
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)


def test_one_writer(tmp_path: Path) -> None:
    """A concurrent writer cannot claim another attempt's directory or change its plan."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from scripts import benchmark_workflow as bench

    ready = Event()
    release = Event()
    plan = {"source": "first"}
    key = bench.digest(plan)
    items = [row | {"attempt": key} for row in records()]
    original = bench.summarize

    def pause(rows: list[dict[str, Any]], attempt: str) -> dict[str, Any]:
        """Stop publication after the write but before the completion receipt."""
        ready.set()
        assert release.wait(10)
        return original(rows, attempt)

    with ThreadPoolExecutor(max_workers=1) as pool, patch.object(bench, "summarize", pause):
        first = pool.submit(bench.publish, tmp_path, plan, items)
        try:
            assert ready.wait(10)
            with pytest.raises(FileNotFoundError):
                bench.readback(tmp_path, key)
            with pytest.raises(FileExistsError):
                bench.publish(tmp_path, {"source": "other"}, items)
        finally:
            release.set()
        first.result(timeout=10)
    assert bench.readback(tmp_path, key) == original(items, key)


def test_denied_storage_is_not_zero(tmp_path: Path) -> None:
    """Propagate denied scans at a phase boundary and inside nested worker storage."""
    import os

    from scripts import benchmark_workflow as bench

    (tmp_path / "scratch").mkdir()
    output = tmp_path / "export"
    with patch.object(bench, "_probe", return_value="1"):
        assert bench._boundary(tmp_path)["output_bytes"] == 0
        with pytest.raises(FileNotFoundError):
            bench._boundary(tmp_path, exported=True)
        output.mkdir()
        (output / "artifact").write_bytes(b"review")
        assert bench._boundary(tmp_path)["output_bytes"] == 6
        scan = os.scandir

        def restricted(folder: Path) -> Any:
            """Deny only the known nonempty directory."""
            if folder == output:
                raise PermissionError("denied")
            return scan(folder)

        with patch.object(os, "scandir", restricted):
            with pytest.raises(PermissionError):
                bench._boundary(tmp_path)
            with pytest.raises(PermissionError):
                bench._files(tmp_path)
        assert bench._files(tmp_path) == 6


def test_worker_scan_failure_holds_attempt(tmp_path: Path) -> None:
    """An unreadable storage guard reaps the worker without issuing a completion."""
    import os
    import subprocess
    import sys

    from examples.capacity_profiles import Host
    from scripts import benchmark_workflow as bench

    path = tmp_path / "attempt"
    host = Host("Apple M5 Pro", "26.7.3", "arm64", "3.12.16", 15, 24, 8, 200, 2, 1)
    scan = os.scandir

    def restricted(folder: Path | int) -> Any:
        """Allow cleanup through its directory descriptor."""
        if isinstance(folder, Path) and folder.parent == path:
            raise PermissionError("private")
        return scan(folder)

    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )
    try:
        with (
            patch.object(bench, "observe", return_value=host),
            patch.object(bench, "_plan", return_value={"power": "ac"}),
            patch.object(bench, "_power", return_value="ac"),
            patch.object(bench, "_tree", side_effect=[1, 0, 0]),
            patch.object(subprocess, "Popen", return_value=child),
            patch.object(os, "scandir", restricted),
            pytest.raises(PermissionError),
        ):
            bench.measure(path)
        assert child.poll() is not None
        assert json.loads((path / "hold.json").read_bytes()) == {
            "reason": "PermissionError",
            "collected": 0,
            "capacity": "unqualified",
        }
        assert not (path / "complete.json").exists()
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
