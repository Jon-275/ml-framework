"""Read disposable roadmap snapshots through the isolated CLI."""

import csv
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PLAN = Path("engineering/roadmap/next-generation")


def view(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Exercise the real offline reader."""
    return subprocess.run(
        [sys.executable, "-BI", "scripts/roadmap.py", "--next", *args],
        cwd=root,
        text=True,
        capture_output=True,
    )


def test_navigation() -> None:
    """Expose a complete work order from the canonical register."""
    result = view(ROOT, "--task", "GTM-03b")
    assert result.returncode == 0, result.stderr
    assert "feat/account-assignment" in result.stdout and "first" in result.stdout
    for option in ([], ["--ready"], ["--batch"], ["--check"]):
        assert view(ROOT, *option).returncode == 0


@pytest.fixture
def plan(tmp_path: Path) -> Path:
    """Reset the mutable state so the tests survive real claims."""
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts/roadmap.py", tmp_path / "scripts")
    shutil.copytree(ROOT / PLAN, tmp_path / PLAN)
    edit(tmp_path, "tasks", {}, reset=True)
    return tmp_path


def edit(
    root: Path, table: str, changes: dict[int, dict[str, str]], *, reset: bool = False
) -> None:
    """Substitute rows in a private fixture."""
    file = root / PLAN / (table + ".csv")
    with file.open() as source:
        rows = list(csv.DictReader(source))
    if reset:
        for row in rows:
            row.update(status="Planned", hold="", assignee="", evidence="", target="")
    for index, delta in changes.items():
        rows[index].update(delta)
    with file.open("w") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize(
    ("table", "key", "value"),
    [
        ("tasks", "depends", "X01a"),
        ("tasks", "depends", "X01b"),
        ("tasks", "depends", "lost"),
        ("tasks", "status", "Done"),
        ("tasks", "status", "Held"),
        ("tasks", "first", ""),
        ("tasks", "priority", "P9"),
        ("tasks", "high", "0"),
        ("tasks", "pr", "missing"),
        ("tasks", "files", "../PRIVATE"),
        ("tasks", "id", "PRIVATE"),
        ("tasks", "acceptance", ""),
        ("milestones", "count", "9"),
        ("prs", "weight", "801"),
        ("prs", "branch", "../PRIVATE"),
        ("scenarios", "rollback", ""),
        ("scenarios", "task", "X01a"),
    ],
)
def test_invalid(plan: Path, table: str, key: str, value: str) -> None:
    """No partial output or raw data echo, even for a single requested task."""
    edit(plan, table, {0: {key: value}})
    result = view(plan, "--task", "GTM-01a")
    assert result.returncode and not result.stdout and "PRIVATE" not in result.stderr


def test_claims(plan: Path) -> None:
    """Busy files suppress suggestions and block conflicting writers."""
    edit(
        plan,
        "tasks",
        {0: dict(status="Active", assignee="Ann", files="tests"), 1: dict(files="tests/Time.py")},
    )
    assert "X01b" in view(plan, "--ready").stdout
    assert "X01b" not in view(plan, "--batch").stdout
    edit(plan, "tasks", {1: dict(status="Review", assignee="Ben")})
    assert view(plan, "--check").returncode
    edit(plan, "tasks", {1: dict(files="other.py", owner="forecast")})
    assert view(plan, "--check").returncode
    edit(plan, "tasks", {1: dict(owner="Methods", assignee="ann")})
    assert view(plan, "--check").returncode


def test_hold_and_finish(plan: Path) -> None:
    """Reopen the root of the graph and check both terminal states."""
    edit(plan, "tasks", {0: dict(status="Held", hold="repeat fixture")})
    assert "repeat fixture" in view(plan).stdout
    with (plan / PLAN / "tasks.csv").open() as source:
        changes = {
            i: dict(status="Done", hold="", evidence=r["proof"] + "@abc123456")
            for i, r in enumerate(csv.DictReader(source))
        }
    edit(plan, "tasks", changes)
    result = view(plan)
    assert result.returncode == 0 and "0–0 person-days" in result.stdout
    assert "local review" in result.stdout
    edit(plan, "tasks", {0: dict(status="Planned", evidence="")})
    assert view(plan, "--check").returncode


@pytest.mark.parametrize(
    ("task", "deps"),
    [("GTM-01a", "X01a X01b"), ("GTM-03a", ""), ("GTM-02a", "GTM-01a"), ("GTM-01d", "X01a")],
)
def test_barriers(plan: Path, task: str, deps: str) -> None:
    """Catch detached GTM work even though patch qualification still references all three."""
    with (plan / PLAN / "tasks.csv").open() as source:
        ids = [r["id"] for r in csv.DictReader(source)]
    edit(plan, "tasks", {ids.index(task): dict(depends=deps)})
    assert view(plan, "--check").returncode


def test_schedule(plan: Path) -> None:
    """One day per task, leaving only the final diamond and its successors."""
    with (plan / PLAN / "tasks.csv").open() as source:
        rows = list(csv.DictReader(source))
    tail = {"GTM-05c", "GTM-05d", "GTM-05e", "R04a", "R04b"}
    changes = {
        i: dict(status="Done", evidence=r["proof"] + "@abc1234")
        if r["id"] not in tail
        else dict(low="1", high="1")
        for i, r in enumerate(rows)
    }
    edit(plan, "tasks", changes)
    result = view(plan)
    assert "low critical 4 " in result.stdout
    assert "low 1 lanes 5" in result.stdout
    assert "high 4 lanes 5" in result.stdout  # same PR serializes the two trial tasks
    assert "pr GTM-F waiting GTM-05c GTM-05d" in result.stdout
    assert "release 1.4.0 waiting" in result.stdout
    (plan / PLAN / "prs.csv").write_bytes(b"\xff")
    broken = view(plan, "--ready")
    assert broken.returncode and not broken.stdout and "Traceback" not in broken.stderr


def test_release_barrier(plan: Path) -> None:
    """Qualification cannot skip a prerequisite picked up only by the evidence PR."""
    edit(plan, "tasks", {6: dict(depends="X01a X01b X01c X01d X01e"), 7: dict(depends="R01a X01f")})
    assert view(plan, "--check").returncode
