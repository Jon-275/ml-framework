"""Run the actual offline interface against isolated, editable registers."""

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(root / "scripts/roadmap.py"), *args],
        cwd=root,
        text=True,
        capture_output=True,
    )


def rows(root: Path, name: str) -> list[dict[str, str]]:
    with (root / f"docs/roadmap/{name}.csv").open() as source:
        return list(csv.DictReader(source))


def save(root: Path, name: str, records: list[dict[str, str]]) -> None:
    with (root / f"docs/roadmap/{name}.csv").open("w") as dest:
        writer = csv.DictWriter(dest, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


@pytest.fixture
def plan(tmp_path: Path) -> Path:
    shutil.copytree(ROOT / "docs/roadmap", tmp_path / "docs/roadmap")
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts/roadmap.py", tmp_path / "scripts")
    tasks = rows(tmp_path, "tasks")
    for task in tasks:
        task.update(status="Planned", evidence="", hold="", low="1", high="2")
    tasks[0].update(status="Done", evidence=tasks[0]["proof"] + "@abcdef1")
    save(tmp_path, "tasks", tasks)
    releases = rows(tmp_path, "releases")
    for release in releases:
        release.update(receipt="", ci_seconds="", rounds="")
    save(tmp_path, "releases", releases)
    return tmp_path


def test_actual_plan() -> None:
    assert run(ROOT, "--check").returncode == 0
    assert "M03b" in run(ROOT, "--task", "M03b").stdout
    assert run(ROOT, "--task", "missing").returncode != 0


@pytest.mark.parametrize(
    ("index", "change"),
    [
        (0, {"id": "M02a"}),
        (0, {"evidence": ""}),
        (0, {"evidence": "pilot@abcdef1"}),
        (0, {"evidence": "local@"}),
        (1, {"depends": "M01a M01a"}),
        (1, {"depends": "M99z"}),
        (1, {"depends": "M02b"}),
        (1, {"depends": "M04a"}),
        (1, {"status": "Held"}),
        (1, {"status": "Ready"}),
        (1, {"status": "Active", "assignee": ""}),
        (1, {"target": "2026-02-30"}),
        (1, {"high": "0"}),
        (1, {"owner": "  "}),
        (1, {"version": "0.1.1"}),
        (2, {"status": "Done", "evidence": "local@abcdef1"}),
    ],
)
def test_bad_record_fails_before_output(plan: Path, index: int, change: dict[str, str]) -> None:
    tasks = rows(plan, "tasks")
    tasks[index].update(change)
    save(plan, "tasks", tasks)
    result = run(plan, "--board")
    assert result.returncode and not result.stdout and "tasks" in result.stderr


@pytest.mark.parametrize("name", ["tasks", "releases", "milestones"])
def test_lost_scope(plan: Path, name: str) -> None:
    save(plan, name, rows(plan, name)[:-1])
    assert run(plan, "--check").returncode != 0


def test_unsafe_and_truncated_input(plan: Path) -> None:
    path = plan / "docs/roadmap/tasks.csv"
    for data in [b"bad,private", b"\xffprivate", path.read_bytes() + b'"private']:
        path.write_bytes(data)
        result = run(plan)
        assert result.returncode and not result.stdout and "private" not in result.stderr


def test_queue_board_and_holds(plan: Path) -> None:
    assert "M02a" in run(plan, "--ready").stdout
    tasks = rows(plan, "tasks")
    tasks[1].update(status="Held", hold="Need </script><img> clearance")
    save(plan, "tasks", tasks)
    assert "M02a" not in run(plan, "--ready").stdout
    html = run(plan, "--board").stdout
    assert html == run(plan, "--board").stdout and "</script><img>" not in html
    data = json.loads(html.split('id="records">')[1].split("</script>")[0])
    assert data["tasks"][1]["hold"] == tasks[1]["hold"]
    assert data["tasks"][2]["state"] == "Waiting"
    count = len(tasks) - 1
    assert f"{count}–{2 * count} person-days" in run(plan).stdout


def test_release_receipts_are_sequential(plan: Path) -> None:
    releases = rows(plan, "releases")
    releases[0]["receipt"] = "v0.1.2@abcdef1"
    save(plan, "releases", releases)
    assert run(plan).returncode
    tasks = rows(plan, "tasks")
    for task in tasks:
        task.update(status="Done", evidence=task["proof"] + "@abcdef1")
    save(plan, "tasks", tasks)
    assert "Recorded" in run(plan).stdout
    releases[0]["receipt"] = ""
    releases[1]["receipt"] = "v0.2.0@abcdef1"
    save(plan, "releases", releases)
    assert run(plan).returncode
