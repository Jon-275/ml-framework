"""Synthetic clocks test paired acceptance independently of any capacity measurement."""

from collections.abc import Iterator
from copy import deepcopy
from typing import Any

import pytest
from scripts import benchmark_workflow as bench

type Record = dict[str, Any]


def _plan() -> Record:
    phases = list(bench.phases("warm"))
    return dict(
        protocol="workflow-pairs/1",
        seed=71,
        old="a" * 40,
        new="b" * 40,
        platform=dict(
            cpu="reference",
            system="test",
            architecture="arm64",
            python="3.12",
            power="fixed",
            filesystem="test",
            memory_bytes=24 * bench.GIB,
            cores=8,
            lock="c" * 64,
            native_threads=bench.THREADS.copy(),
        ),
        cells={
            "renewal-1500x1": dict(
                identity=dict.fromkeys(bench.IDENTITY, "d" * 64),
                old=phases,
                new=phases + ["projection"],
            )
        },
    )


def _records(plan: Record) -> Iterator[Record]:
    key = bench.digest(plan)
    for i, (cell, mode, repeat, side) in enumerate(bench.paired_order(plan)):
        config = plan["cells"][cell]
        value = 4000 if repeat < 2 else 100 * (repeat - 1)
        measures = {}
        for phase in (["startup"] if mode == "cold" else []) + config[side]:
            counters = dict.fromkeys(bench.COUNTERS, value)
            counters.update(output_bytes=0, warnings=0, retries=0)
            if side == "new" and phase == "fit":
                counters["wall_ns"] += value // 10
            measures[phase] = counters
        yield dict(
            attempt=key,
            platform=bench.digest(plan["platform"]),
            revision=plan[side],
            identity=deepcopy(config["identity"]),
            cell=cell,
            mode=mode,
            repeat=repeat,
            side=side,
            pid=i + 1
            if mode == "cold"
            else 10000 + list(bench.MATRIX).index(cell) * 2 + int(side == "new"),
            call=0 if mode == "cold" else repeat,
            phases=measures,
            integrity=True,
            wall_ns=10**6,
            rss_bytes=10**6,
            temporary_bytes=10**6,
            compute_threads=1,
            available_bytes=6 * bench.GIB,
            scratch_bytes=2 * bench.GIB,
            required_bytes=bench.GIB,
        )


def test_bench() -> None:
    """Distinct calls, matched phases and held-out warmups yield known paired statistics."""
    plan = _plan()
    key = bench.digest(plan)
    records = list(_records(plan))
    assert len(records) == 88
    assert [r["side"] for r in records[:4]] in (
        ["old", "new", "new", "old"],
        ["new", "old", "old", "new"],
    )
    summary = bench.compare(plan, records, key)
    assert summary["status"] == "partial" and summary["missing"]
    assert summary["capacity"] == "unqualified"
    cell = summary["cells"]["renewal-1500x1"]
    assert "startup" in cell["cold"] and "startup" not in cell["warm"]
    for mode in ("cold", "warm"):
        fit = cell[mode]["fit"]["wall_ns"]
        assert fit["old"] == dict(n=20, p50=1050, p95=1900, mad=500)
        assert fit["new"]["p95"] == 2090
        assert fit["paired_ratio"] == dict(n=20, p50=1.1, p95=1.1, mad=0)
        assert fit["paired_delta"]["p50"] == 105
        assert cell[mode]["fit"]["output_bytes"]["paired_ratio"] is None
        assert cell[mode]["projection"]["wall_ns"]["old"] is None
    with pytest.raises(ValueError):
        bench.compare(plan, records[:-1], key)
    with pytest.raises(ValueError):
        bench.compare(plan, records + [records[0]], key)
    with pytest.raises(ValueError):
        bench.compare(plan, records, "0" * 64)
    with pytest.raises(ValueError):
        bench.compare(plan, [records[1], records[0], *records[2:]], key)
    for record in records:
        if record["side"] == "new":
            record["phases"]["fit"]["wall_ns"] *= 2
            record["phases"]["render"]["rss_bytes"] *= 2
    review = bench.compare(plan, records, key)
    assert review["status"] == "investigate"
    assert any("fit" in reason for reason in review["alerts"])
    assert any("render" in reason for reason in review["alerts"])


@pytest.mark.parametrize(
    "change",
    [
        {"wall_ns": 600 * 10**9 + 1},
        {"rss_bytes": 4 * bench.GIB + 1},
        {"temporary_bytes": bench.GIB + 1},
        {"integrity": False},
        {"compute_threads": 2},
        {"available_bytes": 6 * bench.GIB - 1},
        {"scratch_bytes": 100},
        {"revision": "1" * 40},
        {"platform": "e" * 64},
        {"call": True},
        {"identity": {}},
        {"phases": {}},
    ],
)
def test_abort(change: Record) -> None:
    """The first unsafe warmup must halt consumption before the subsequent observation."""
    plan = _plan()

    def unsafe() -> Iterator[Record]:
        yield next(_records(plan)) | change
        pytest.fail("continued after an invalid sample")

    with pytest.raises(ValueError):
        bench.compare(plan, unsafe(), bench.digest(plan))


def test_matrix() -> None:
    """Every synthetic cell reports both modes and requires its smaller profile first."""
    plan = _plan()
    for cell, required in bench.MATRIX.items():
        if cell not in plan["cells"]:
            plan["cells"][cell] = dict(
                identity=dict.fromkeys(bench.IDENTITY, bench.digest(cell)),
                old=list(required),
                new=list(required),
            )
    complete = bench.compare(plan, _records(plan), bench.digest(plan))
    assert complete["status"] == "measured"
    assert complete["capacity"] == "unqualified" and not complete["missing"]
    assert len(complete["cells"]) == 19
    del plan["cells"]["clusters-2"]
    with pytest.raises(ValueError):
        bench.compare(plan, _records(plan), bench.digest(plan))


def test_thresholds_and_warm_identity() -> None:
    """An isolated tail change needs review when median performance is identical."""
    plan = _plan()
    records = list(_records(plan))
    for row in records:
        if row["side"] == "new" and row["repeat"] >= 20:
            row["phases"]["readback"]["wall_ns"] *= 2
    report = bench.compare(plan, records, bench.digest(plan))
    assert report["status"] == "investigate" and len(report["alerts"]) == 2
    records[-1]["pid"] = 77777
    with pytest.raises(ValueError):
        bench.compare(plan, records, bench.digest(plan))
