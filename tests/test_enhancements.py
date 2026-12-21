"""Exercise the local enhancement register through its command line."""

import csv
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PLAN = Path("engineering/roadmap/enhancements")
Row = dict[str, str]


def run(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Read a complete snapshot, even for one task."""
    return subprocess.run(
        [sys.executable, "-BI", "scripts/roadmap.py", "--enhancements", *args],
        cwd=root,
        text=True,
        capture_output=True,
    )


def read(root: Path, name: str = "tasks") -> list[Row]:
    """Load a register for a disposable test."""
    with (root / PLAN / f"{name}.csv").open() as source:
        return list(csv.DictReader(source))


def save(root: Path, tasks: list[Row]) -> None:
    """Write a disposable snapshot."""
    with (root / PLAN / "tasks.csv").open("w") as dest:
        writer = csv.DictWriter(dest, fieldnames=tasks[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(tasks)


def complete(task: Row) -> None:
    """Attach a synthetic proof to a simulated completion."""
    task.update(status="Done", evidence=task["proof"] + "@abcdef123456")


@pytest.fixture
def plan(tmp_path: Path) -> Path:
    """Keep the fixture independent of actual execution progress."""
    shutil.copytree(ROOT / PLAN, tmp_path / PLAN)
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts/roadmap.py", tmp_path / "scripts")
    tasks = read(tmp_path)
    for t in tasks:
        t.update(status="Planned", evidence="", hold="", assignee="", target="", low="1", high="2")
    save(tmp_path, tasks)
    return tmp_path


def test_real_plan() -> None:
    """The live register is consistent and its total counts remaining work once."""
    check = run(ROOT, "--check")
    assert check.returncode == 0 and "consistent" in check.stdout
    tasks = read(ROOT)
    remaining = [t for t in tasks if t["status"] != "Done"]
    effort = "–".join(str(sum(int(t[k]) for t in remaining)) for k in ("low", "high"))
    report = run(ROOT)
    assert report.returncode == 0 and f"{effort} person-days" in report.stdout
    assert "enhancements/README.md" in (ROOT / PLAN.parent / "README.md").read_text()


def test_local_dispatch(plan: Path) -> None:
    """Parallel tasks have separate owners. A busy lane leaves other work available."""
    tasks = read(plan)
    index = {t["id"]: t for t in tasks}
    before = (plan / PLAN / "tasks.csv").read_bytes()
    first = run(plan, "--batch")
    assert first.returncode == 0 and first.stdout == run(plan, "--batch").stdout
    assert [line.split()[0] for line in first.stdout.splitlines()] == [
        "N01a",
        "N05a",
        "N06a",
        "N07a",
    ]
    assert before == (plan / PLAN / "tasks.csv").read_bytes()
    complete(index["N01a"])
    index["N05a"].update(status="Held", hold="Need fixture")
    save(plan, tasks)
    ready = run(plan, "--ready").stdout
    assert "N01b" in ready and "N05a" not in ready and "N05b" not in ready
    assert "Need fixture" in run(plan).stdout
    task = run(plan, "--task", "N05b").stdout
    assert all(item in task for item in ("Waiting", "N05a", "acceptance", "recovery", "owner"))
    index["N01b"].update(status="Review", assignee="first")
    save(plan, tasks)
    assert "N06a" in run(plan, "--batch").stdout
    assert "N01b" not in run(plan, "--batch").stdout


def test_finish_and_reopen(plan: Path) -> None:
    """All work can finish, but reopening invalidates downstream completion."""
    tasks = read(plan)
    for t in tasks:
        complete(t)
    save(plan, tasks)
    assert "0–0 person-days" in run(plan).stdout
    assert "complete" in run(plan, "--ready").stdout
    tasks[0].update(status="Planned", evidence="")
    save(plan, tasks)
    assert run(plan, "--check").returncode != 0
    for t in tasks:
        t.update(status="Held", evidence="", hold="Investigate")
    save(plan, tasks)
    assert "unfinished" in run(plan, "--batch").stdout


@pytest.mark.parametrize(
    "change",
    [
        {"id": "N01b"},
        {"depends": "N99a"},
        {"depends": "N01b"},
        {"status": "Done"},
        {"status": "Review"},
        {"status": "Held"},
        {"status": "Ready"},
        {"evidence": "review@PRIVATE"},
        {"high": "0"},
        {"priority": "PRIVATE"},
        {"target": "2027-02-30"},
        {"title": "PRIVATE\nline"},
    ],
)
def test_invalid_task(plan: Path, change: Row) -> None:
    """An invalid record blocks even queries for other rows."""
    tasks = read(plan)
    tasks[0].update(change)
    save(plan, tasks)
    result = run(plan, "--task", "N05a")
    assert result.returncode and not result.stdout and "PRIVATE" not in result.stderr


def test_dependency_closure_and_claims(plan: Path) -> None:
    """A syntactically valid DAG must still join at the final review."""
    tasks = read(plan)
    index = {t["id"]: t for t in tasks}
    index["N01a"].update(status="Active", assignee="first")
    index["N05a"].update(status="Review", assignee="first")
    save(plan, tasks)
    assert run(plan, "--check").returncode
    index["N05a"]["assignee"] = "second"
    save(plan, tasks)
    assert run(plan, "--check").returncode == 0
    tasks[-1]["depends"] = ""
    save(plan, tasks)
    assert run(plan, "--check").returncode


def test_unreadable_input(plan: Path) -> None:
    """Never print stale or partial results after a read failure."""
    bad = run(plan, "--task", "PRIVATE")
    assert bad.returncode and not bad.stdout and "PRIVATE" not in bad.stderr
    path = plan / PLAN / "milestones.csv"
    original = path.read_bytes()
    for data in (original + b'"PRIVATE', original[:-80], b"\xffPRIVATE"):
        path.write_bytes(data)
        result = run(plan, "--ready")
        assert result.returncode and not result.stdout and "PRIVATE" not in result.stderr
    path.unlink()
    assert run(plan, "--check").returncode
    path.write_bytes(original)
    assert run(plan, "--check").returncode == 0


def test_busy_lane_and_assignee(plan: Path) -> None:
    """Review occupies a lane and its reviewer until the integrator closes the task."""
    tasks = read(plan)
    index = {t["id"]: t for t in tasks}
    complete(index["N01a"])
    index["N01b"].update(status="Review", assignee="Analyst")
    index["N05a"]["assignee"] = "analyst"
    save(plan, tasks)
    ready = run(plan, "--ready").stdout
    batch = run(plan, "--batch").stdout
    assert all(k in ready and k not in batch for k in ("N01c", "N02a", "N05a"))
    index["N02a"].update(status="Active", assignee="second")
    save(plan, tasks)
    assert run(plan, "--check").returncode


def test_all_batches_finish_locally(plan: Path) -> None:
    """Walk the DAG through real dispatch without assuming a fixed number of workers."""
    tasks = read(plan)
    index = {t["id"]: t for t in tasks}
    seen: set[str] = set()
    while len(seen) < len(tasks):
        lines = run(plan, "--batch").stdout.splitlines()
        ids = {line.split()[0] for line in lines}
        assert ids and ids.isdisjoint(seen)
        assert len(lines) == len(ids) == len({line.split()[2] for line in lines})
        for key in ids:
            assert set(index[key]["depends"].split()) <= seen
            complete(index[key])
        seen.update(ids)
        save(plan, tasks)
    assert ids == {"N14c"}
    assert "complete" in run(plan, "--batch").stdout


def test_local_proof_only(plan: Path) -> None:
    """Keep legacy field pilots out of the local-only gate."""
    tasks = read(plan)
    tasks[0]["proof"] = "pilot"
    complete(tasks[0])
    save(plan, tasks)
    assert run(plan, "--check").returncode


def test_priority_before_register_order(plan: Path) -> None:
    """Different priorities in the same lane compete before a task is claimed."""
    tasks = read(plan)
    index = {t["id"]: t for t in tasks}
    complete(index["N01a"])
    index["N01b"]["priority"] = "P2"
    index["N01c"]["priority"] = "P1"
    index["N02a"]["priority"] = "P0"
    save(plan, tasks)
    ready = run(plan, "--ready").stdout
    assert ready.index("N02a") < ready.index("N01c") < ready.index("N01b")
    batch = run(plan, "--batch").stdout
    assert "N02a" in batch and "N01b" not in batch and "N01c" not in batch
