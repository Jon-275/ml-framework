"""Exercise four bounded faults with private fake destinations."""

import io
import sqlite3
from contextlib import AbstractContextManager, redirect_stderr, redirect_stdout
from pathlib import Path
from shutil import copytree
from unittest.mock import patch

import pytest
from examples import recovery_profile as r


@pytest.mark.parametrize("fault", [0, 1])
def test_local_recovery(fault: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    marker = tmp_path / "control.sqlite"
    marker.write_text("PRIVATE")
    with patch("socket.socket.connect", side_effect=AssertionError):
        rows, repeat, mode, elapsed, peak, wait, restore, calls, receipts = r.measure(180, 1, fault)
    assert (rows, repeat, mode, calls, receipts) == (180, 1, fault, 1 + fault, 1)
    assert elapsed > restore > 0 and peak > 0 and (wait > 0) == bool(fault)
    assert list(tmp_path.iterdir()) == [marker] and marker.read_text() == "PRIVATE"


@pytest.mark.parametrize("damage", ["copy", "receiver", "pin", "busy"])
def test_bad_trial_withheld(damage: str) -> None:
    original = copytree

    def corrupt(source: Path, dest: Path) -> Path:
        original(source, dest)
        (dest / "extra").write_text("PRIVATE")
        return dest

    problems: dict[str, AbstractContextManager[object]] = {
        "copy": patch.object(r, "copytree", corrupt),
        "receiver": patch.object(r, "_accept", return_value=None),
        "pin": patch.object(r, "inspect_run", side_effect=ValueError("PRIVATE")),
        "busy": patch.object(r, "_pressure", side_effect=sqlite3.OperationalError("PRIVATE")),
    }
    out, err = io.StringIO(), io.StringIO()
    with problems[damage], redirect_stdout(out), redirect_stderr(err):
        assert r.main(["180", "1", "1"]) == 2
    assert not out.getvalue() and "PRIVATE" not in err.getvalue()


def test_fixed_inputs() -> None:
    for case in ((0, 1, 0), (180, 21, 1), (180, 1, 2)):
        with pytest.raises(ValueError):
            r.measure(*case)


def test_local_entry_points(tmp_path: Path) -> None:
    from importlib.metadata import distribution

    from ml_delivery.cli import build_parser

    scripts = {
        point.name: point.value
        for package in ("ml-contracts", "ml-http", "ml-framework", "ml-adapters", "ml-delivery")
        for point in distribution(package).entry_points
        if point.group == "console_scripts"
    }
    assert scripts == {
        "ml-contracts": "ml_contracts.cli:main",
        "ml-delivery": "ml_delivery.cli:main",
        "ml-skills": "ml_delivery.skill_distribution:main",
    }
    for verb in ("serve", "deploy", "managed"):
        with pytest.raises(SystemExit) as blocked:
            build_parser().parse_args(["--workspace", str(tmp_path / "trial"), verb])
        assert blocked.value.code == 2
    assert not list(tmp_path.iterdir())


def test_recorded_trials() -> None:
    import csv
    import math
    from statistics import quantiles

    with (
        Path(__file__).parents[1] / "examples/fixtures/measurements/recovery.csv"
    ).open() as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == list(r.COLUMNS)
        runs = list(reader)
    order = [
        (size, pair, mode)
        for pair in range(1, 21)
        for size in (1311, 8800, 17379)
        for mode in ((0, 1) if pair % 2 else (1, 0))
    ]
    assert len(runs) == 120
    for trial, identity in zip(runs, order, strict=True):
        assert tuple(int(trial[name]) for name in r.COLUMNS[:3]) == identity
        assert all(math.isfinite(float(v)) for v in trial.values())
        assert float(trial["elapsed_ms"]) > float(trial["restore_ms"]) > 0
        assert float(trial["peak_mib"]) > 0 and float(trial["wait_ms"]) >= 0
        assert (float(trial["wait_ms"]) > 0) == bool(identity[2])
        assert (int(trial["calls"]), int(trial["receipts"])) == (1 + identity[2], 1)
    observations = []
    for size in (1311, 8800, 17379):
        for mode in (0, 1):
            group = [
                trial
                for trial in runs
                if (int(trial["rows"]), int(trial["degraded"])) == (size, mode)
            ]

            def p95(field: str, cohort: list[dict[str, str]] = group) -> float:
                return quantiles([float(t[field]) for t in cohort], n=100, method="inclusive")[94]

            peak = max(float(t["peak_mib"]) for t in group)
            label = "Interrupted" if mode else "Clean"
            observations.append(
                [
                    f"{size:,}",
                    label,
                    f"{p95('elapsed_ms'):.1f}",
                    f"{peak:.1f}",
                    f"{p95('wait_ms'):.1f}",
                    f"{p95('restore_ms'):.1f}",
                ]
            )
    path = (
        Path(__file__).parents[1]
        / "examples/fixtures/measurements/reliability-recovery-expected.csv"
    )
    with path.open() as stream:
        assert observations == list(csv.reader(stream))


@pytest.mark.parametrize(
    "failure", ["attempts", "notices", "run_id", "job_id", "notice_id", "code"]
)
def test_missing_history_before_copy(failure: str) -> None:
    from contextlib import closing

    from ml_contracts.sqlite import connect_sqlite

    job = r._job

    def incomplete(root: Path, mode: int) -> str:
        key = job(root, mode)
        with closing(connect_sqlite(root / "control.sqlite")) as db, db:
            if failure == "attempts":
                db.execute("DELETE FROM occurrence_attempts")
            elif failure == "notices":
                db.execute("DELETE FROM notices")
            else:
                db.execute(
                    "UPDATE notices SET payload=json_set(payload,?,?) WHERE rowid=1",
                    ("$." + failure, "timeout" if failure == "code" else "other"),
                )
        return key

    with patch.object(r, "_job", incomplete), pytest.raises(ValueError, match="history"):
        r.measure(180, 1, 1)
