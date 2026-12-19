"""Durable single-operator selection against the independent M15a ridge formula."""

import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ml_adapters.control import LockBusyError
from ml_contracts import ColumnSpec, DatasetSpec, ModelContract, SplitSpec
from ml_delivery import selection as search
from ml_delivery.models import public_model

START = datetime(2026, 1, 1, tzinfo=UTC)
GRID = (1.0, 0.001, 100.0)
DATA = DatasetSpec(
    dataset_id="search-panel",
    columns=(
        ColumnSpec(name="at", dtype="datetime"),
        ColumnSpec(name="x", dtype="float"),
        ColumnSpec(name="y", dtype="float", availability="after_outcome"),
    ),
    primary_key=("at",),
    features=("x",),
    target="y",
    time_column="at",
    split=SplitSpec(strategy="temporal", label_horizon=2),
)
TIMES = tuple(START + timedelta(days=i) for i in range(11))
ROWS = pd.DataFrame(
    {"at": TIMES, "x": list(map(float, range(11))), "y": list(map(float, range(11)))}
)


def candidate(alpha: float) -> ModelContract:
    config = public_model(DATA, "ridge").model_dump()
    config["algorithm"]["parameters"]["alpha"] = alpha
    return ModelContract.model_validate(config)


PLAN = search.Plan(
    candidates=tuple(candidate(alpha) for alpha in GRID),
    folds=2,
    seconds=60,
    seed=42,
    mature=tuple(t + timedelta(hours=36) for t in TIMES),
    as_of=START + timedelta(days=11, hours=18),
    outer="c6aa8485cffb5509365655b5491c43f6b9840c37ac0ed10c07723282ca26f0cf",
    source=hashlib.sha256(b"synthetic-periods-v1").hexdigest(),
    lock=hashlib.sha256((Path(__file__).resolve().parents[1] / "uv.lock").read_bytes()).hexdigest(),
)


def test_restart_after_process_exit(tmp_path: Path) -> None:
    pin = search.freeze(PLAN, ROWS)
    control = search.run(tmp_path / "control", PLAN, ROWS, pin)
    assert control.ordinal == 1 and control.winner == PLAN.candidates[1]
    assert control.baseline == 5.25 and control.completed == 3
    for attempt, alpha in zip(control.attempts, GRID, strict=True):
        errors = []
        assert [i for i, _ in attempt.predictions] == list(range(5, 11))
        for i, actual in attempt.predictions:
            n = 4 if i < 8 else 7
            mean = (n - 1) / 2
            expected = mean + (i - mean) * n / (n + alpha)
            assert actual == pytest.approx(expected, abs=1e-12)
            errors.append(abs(i - expected))
        assert attempt.score == pytest.approx(sum(errors) / 6, abs=1e-12)
    code = """import os,sys
from pathlib import Path
import pandas as pd
from ml_delivery import selection as search
plan=search.Plan.model_validate_json(sys.stdin.readline())
data=pd.DataFrame({'at':[t-pd.Timedelta(hours=36) for t in plan.mature],
                   'x':range(11),'y':range(11)})
original=search.make_regressor
def crash(algorithm,*args):
    if algorithm.parameters['alpha']==float(sys.argv[3]):
        os._exit(31)
    return original(algorithm,*args)
search.make_regressor=crash
search.run(Path(sys.argv[1]),plan,data,sys.argv[2])
"""
    for index in (0, 1):
        root = tmp_path / str(index)
        result = subprocess.run(
            [sys.executable, "-IB", "-c", code, str(root), pin, str(GRID[index])],
            input=PLAN.model_dump_json(),
            text=True,
            timeout=90,
            check=False,
        )
        assert result.returncode == 31
        restored = search.run(root, PLAN, ROWS, pin, resume=True)
        assert restored.ordinal == 1 - index
        assert restored.attempts[index].state == "interrupted"
        assert (restored.completed, restored.interrupted, restored.unused) == (2, 1, 0)
        saved = (root / "search.json").read_bytes()
        with patch.object(search, "make_regressor", side_effect=AssertionError):
            assert search.run(root, PLAN, ROWS, pin, resume=True) == restored
        assert (root / "search.json").read_bytes() == saved


def test_changed_plan_and_saved_bytes(tmp_path: Path) -> None:
    pin = search.freeze(PLAN, ROWS)
    with pytest.raises(FileNotFoundError):
        search.run(tmp_path, PLAN, ROWS, pin, resume=True)
    search.run(tmp_path, PLAN, ROWS, pin)
    with pytest.raises(FileExistsError):
        search.run(tmp_path, PLAN, ROWS, pin)
    path = tmp_path / "search.json"
    saved = path.read_bytes()
    for edit in (
        {"seed": 7},
        {"source": "a" * 64},
        {"lock": "b" * 64},
        {"seconds": 61},
        {"folds": 3},
        {"candidates": PLAN.candidates[::-1]},
        {"mature": (TIMES[5], *PLAN.mature[1:])},
    ):
        with pytest.raises(ValueError):
            search.run(tmp_path, PLAN.model_copy(update=edit), ROWS, pin, resume=True)
    for rows in (ROWS[::-1], ROWS.assign(x=ROWS.x + 1), ROWS.assign(y=ROWS.y + 1)):
        with pytest.raises(ValueError):
            search.run(tmp_path, PLAN, rows, pin, resume=True)
    changed = ROWS.assign(y=ROWS.y + 2)
    with pytest.raises(ValueError):
        search.run(tmp_path, PLAN, changed, search.freeze(PLAN, changed), resume=True)
    with patch.object(search, "runtime_digest", return_value="a" * 64), pytest.raises(ValueError):
        search.run(tmp_path, PLAN, ROWS, pin, resume=True)
    assert path.read_bytes() == saved
    for broken in (saved[:-2], b"{}", saved.replace(b"completed", b"interrupted"), b"PRIVATE"):
        path.write_bytes(broken)
        with pytest.raises(ValueError) as exc:
            search.run(tmp_path, PLAN, ROWS, pin, resume=True)
        assert "PRIVATE" not in str(exc.value) and path.read_bytes() == broken


def test_deadline_downtime_and_clock_fault(tmp_path: Path) -> None:
    pin = search.freeze(PLAN, ROWS)
    with (
        patch.object(search, "_clock", return_value=lambda: 100),
        patch.object(search, "make_regressor", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        search.run(tmp_path, PLAN, ROWS, pin)
    path = tmp_path / "search.json"
    charged = path.read_bytes()
    with patch.object(search, "_clock", return_value=lambda: 99), pytest.raises(ValueError):
        search.run(tmp_path, PLAN, ROWS, pin, resume=True)
    assert path.read_bytes() == charged
    with patch.object(search, "_clock", return_value=lambda: 60_000_000_100):
        result = search.run(tmp_path, PLAN, ROWS, pin, resume=True)
    assert result.interrupted == 1 and result.unused == 2 and result.winner is None


def test_serial_and_late_result(tmp_path: Path) -> None:
    pin = search.freeze(PLAN, ROWS)
    entered = Event()
    release = Event()
    time = 1
    calls = 0

    def predict(*args: object) -> list[float]:
        nonlocal time, calls
        calls += 1
        entered.set()
        assert release.wait(10)
        if calls == 2:
            time += 60_000_000_000
        return [1.0, 2.0, 3.0]

    with (
        patch.object(search, "_clock", return_value=lambda: time),
        patch.object(search, "regression_values", predict),
        ThreadPoolExecutor(1) as pool,
    ):
        first = pool.submit(search.run, tmp_path, PLAN, ROWS, pin)
        try:
            assert entered.wait(10)
            with pytest.raises(LockBusyError):
                search.run(tmp_path, PLAN, ROWS, pin, resume=True)
        finally:
            release.set()
        result = first.result(timeout=10)
    assert calls == 2
    assert result.timed_out == 1 and result.unused == 2 and result.winner is None


@settings(max_examples=12, deadline=None)
@given(st.lists(st.sampled_from(["fail", "interrupt", "ok", "timeout"]), min_size=3, max_size=3))
def test_recovery_sequences(events: list[str]) -> None:
    from tempfile import TemporaryDirectory

    pin = search.freeze(PLAN, ROWS)
    seen: list[int] = []

    def trial(*args: object) -> tuple[tuple[int, float], ...]:
        ordinal = len(seen)
        seen.append(ordinal)
        if events[ordinal] == "interrupt":
            raise KeyboardInterrupt
        if events[ordinal] == "fail":
            raise ValueError("PRIVATE")
        if events[ordinal] == "timeout":
            raise TimeoutError
        return tuple((i, float(i)) for i in range(5, 11))

    with TemporaryDirectory() as root, patch.object(search, "_trial", trial):
        for attempt in range(4):
            try:
                answer = search.run(Path(root), PLAN, ROWS, pin, resume=attempt > 0)
                break
            except KeyboardInterrupt:
                continue
        assert seen == [0, 1, 2]
        assert answer.ordinal == (events.index("ok") if "ok" in events else None)
        assert (answer.failed, answer.interrupted, answer.timed_out) == tuple(
            events.count(s) for s in ("fail", "interrupt", "timeout")
        )
        assert b"PRIVATE" not in (Path(root) / "search.json").read_bytes()


@pytest.mark.parametrize("after", [False, True])
def test_atomic_finish(tmp_path: Path, after: bool) -> None:
    pin = search.freeze(PLAN, ROWS)
    original = os.replace

    def fail(source: Path, target: Path) -> None:
        if b"completed" in Path(source).read_bytes():
            if after:
                original(source, target)
            raise OSError("disk full")
        original(source, target)

    with patch.object(os, "replace", fail), pytest.raises(OSError):
        search.run(tmp_path, PLAN, ROWS, pin)
    assert json.loads((tmp_path / "search.json").read_text())
    result = search.run(tmp_path, PLAN, ROWS, pin, resume=True)
    assert result.completed == 2 + int(after) and result.interrupted == int(not after)
    assert result.ordinal == 1


def test_charged_start_write_expires_before_fit(tmp_path: Path) -> None:
    stamp = 10
    pin = search.freeze(PLAN, ROWS)
    save = search._save

    def slow(path: Path, ledger: search._Ledger) -> None:
        nonlocal stamp
        save(path, ledger)
        stamp += 60_000_000_000

    with (
        patch.object(search, "_clock", return_value=lambda: stamp),
        patch.object(search, "_save", slow),
        patch.object(search, "make_regressor", side_effect=AssertionError),
    ):
        result = search.run(tmp_path, PLAN, ROWS, pin)
    assert result.timed_out == 1 and result.unused == 2 and result.ordinal is None


def test_invalid_predictions_and_saved_score(tmp_path: Path) -> None:
    pin = search.freeze(PLAN, ROWS)
    points = tuple((i, float(i)) for i in range(5, 11))
    with patch.object(
        search,
        "_trial",
        side_effect=[points[:-1], points[::-1], points[:-1] + ((10, float("nan")),)],
    ):
        failed = search.run(tmp_path / "bad", PLAN, ROWS, pin)
    assert failed.failed == 3 and failed.winner is None
    search.run(tmp_path, PLAN, ROWS, pin)
    path = tmp_path / "search.json"
    saved = search._Record.model_validate_json(path.read_bytes()).ledger
    for change in ({"score": 0.0}, {"state": "started"}, {"ordinal": 1}, {"predictions": points}):
        stale = saved.attempts[0].model_copy(update=change)
        altered = saved.model_copy(update={"attempts": (stale, *saved.attempts[1:])})
        data = search._Record(ledger=altered, checksum=altered.digest()).model_dump_json()
        path.write_text(data)
        with pytest.raises(ValueError):
            search.run(tmp_path, PLAN, ROWS, pin, resume=True)
        assert path.read_text() == data


@pytest.mark.parametrize("solver", ["sag", "saga", "auto"])
def test_solver_must_be_reproducible(solver: str) -> None:
    other = candidate(1)
    other.algorithm.parameters["solver"] = solver
    with pytest.raises(ValueError):
        search.freeze(PLAN.model_copy(update={"candidates": (other,)}), ROWS)


def test_refuse_equivalent_and_paused_candidates() -> None:
    alias = candidate(1.0)
    alias = alias.model_copy(
        update={"algorithm": alias.algorithm.model_copy(update={"algorithm_id": "sklearn.ridge"})}
    )
    default = candidate(1.0)
    del default.algorithm.parameters["alpha"]
    for other in (
        alias,
        default,
        candidate(1),
        candidate(2).model_copy(update={"lifecycle": "paused"}),
    ):
        with pytest.raises(ValueError):
            search.freeze(PLAN.model_copy(update={"candidates": (candidate(1.0), other)}), ROWS)


def test_factory_is_never_reusable() -> None:
    from ml_framework import algorithm_catalog
    from ml_framework.model_registry import AlgorithmRegistration, register_algorithm

    def factory(*args: object) -> object:
        raise AssertionError

    with pytest.deprecated_call():
        register_algorithm(
            AlgorithmRegistration(algorithm_id="search-test", task="regression", factory=factory)
        )
    try:
        model = candidate(1)
        algorithm = model.algorithm.model_copy(update={"algorithm_id": "search-test"})
        with pytest.raises(ValueError):
            search.freeze(
                PLAN.model_copy(
                    update={"candidates": (model.model_copy(update={"algorithm": algorithm}),)}
                ),
                ROWS,
            )
    finally:
        algorithm_catalog.unregister("search-test")


@pytest.mark.parametrize("integer", [False, True])
def test_targets_before_charging(integer: bool) -> None:
    target = DATA.columns[-1].model_copy(
        update={"dtype": "integer" if integer else "float", "nullable": True}
    )
    spec = DATA.model_copy(update={"columns": (*DATA.columns[:-1], target)})
    plan = PLAN.model_copy(
        update={"candidates": (candidate(1).model_copy(update={"dataset": spec}),)}
    )
    with pytest.raises(ValueError):
        search.freeze(plan, ROWS.assign(y=[2**54 + 1] * 11))
    for index in (0, 4, 10):
        missing = ROWS.copy()
        missing.loc[index, "y"] = float("nan")
        with pytest.raises(ValueError):
            search.freeze(plan, missing)


def test_frame_metadata_must_not_reach_estimator(tmp_path: Path) -> None:
    data = ROWS.copy()
    data.attrs["PRIVATE"] = data.y.tolist()
    with pytest.raises(ValueError, match="metadata"):
        search.run(tmp_path, PLAN, data, search.freeze(PLAN, ROWS))
    assert not (tmp_path / "search.json").exists()


def test_float_conversion_cannot_alias_labels(tmp_path: Path) -> None:
    from decimal import Decimal

    data = ROWS.assign(y=[2**54] * 11)
    pin = search.freeze(PLAN, data)
    search.run(tmp_path, PLAN, data, pin)
    saved = (tmp_path / "search.json").read_bytes()
    for altered in (str(2**54 + 1), Decimal(2**54 + 1)):
        changed = data.astype({"y": "object"})
        changed["y"] = pd.Series([2**54] * 10 + [altered], dtype=object)
        with pytest.raises(ValueError):
            search.freeze(PLAN, changed)
        with pytest.raises(ValueError):
            search.run(tmp_path, PLAN, changed, pin, resume=True)
        assert (tmp_path / "search.json").read_bytes() == saved


def test_categorical_column_metadata_cannot_reach_fit(tmp_path: Path) -> None:
    data = ROWS.copy()
    data.columns = pd.CategoricalIndex(data.columns, categories=[*data.columns, "PRIVATE"])
    with pytest.raises(ValueError, match="metadata"):
        search.run(tmp_path, PLAN, data, search.freeze(PLAN, ROWS))
    assert not (tmp_path / "search.json").exists()
