"""Run the actual offline interface against isolated, editable registers."""

import csv
import re
import shutil
import subprocess
import sys
import tomllib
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
    with (root / f"engineering/roadmap/{name}.csv").open() as source:
        return list(csv.DictReader(source))


def save(root: Path, name: str, records: list[dict[str, str]]) -> None:
    with (root / f"engineering/roadmap/{name}.csv").open("w") as dest:
        writer = csv.DictWriter(dest, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


@pytest.fixture
def plan(tmp_path: Path) -> Path:
    shutil.copytree(ROOT / "engineering/roadmap", tmp_path / "engineering/roadmap")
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
        release.pop("included_in", None)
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
        (2, {"status": "Active", "assignee": "owner"}),
        (2, {"status": "Review", "assignee": "owner"}),
        (2, {"status": "Done", "evidence": "local@abcdef1"}),
    ],
)
def test_bad_record_fails_before_output(plan: Path, index: int, change: dict[str, str]) -> None:
    tasks = rows(plan, "tasks")
    tasks[index].update(change)
    save(plan, "tasks", tasks)
    result = run(plan, "--ready")
    assert result.returncode and not result.stdout and "tasks" in result.stderr


@pytest.mark.parametrize("name", ["tasks", "releases", "milestones"])
def test_lost_scope(plan: Path, name: str) -> None:
    save(plan, name, rows(plan, name)[:-1])
    assert run(plan, "--check").returncode != 0


def test_unsafe_and_truncated_input(plan: Path) -> None:
    path = plan / "engineering/roadmap/tasks.csv"
    for data in [b"bad,private", b"\xffprivate", path.read_bytes() + b'"private']:
        path.write_bytes(data)
        result = run(plan)
        assert result.returncode and not result.stdout and "private" not in result.stderr


def test_queue_and_holds(plan: Path) -> None:
    assert "M02a" in run(plan, "--ready").stdout
    tasks = rows(plan, "tasks")
    tasks[1].update(status="Held", hold="Need pilot clearance")
    save(plan, "tasks", tasks)
    assert "M02a" not in run(plan, "--ready").stdout
    assert "Need pilot clearance" in run(plan).stdout
    assert "Waiting" in run(plan, "--task", "M02b").stdout
    assert run(plan).stdout == run(plan).stdout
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
    lines = run(plan).stdout.splitlines()
    assert lines[1].split()[:2] == ["0.1.2", "Recorded"]
    assert lines[2].split()[:2] == ["0.2.0", "Review"]
    releases[0]["receipt"] = "v0.2.0@abcdef1"
    save(plan, "releases", releases)
    assert run(plan).returncode
    releases[0]["receipt"] = ""
    save(plan, "releases", releases)
    lines = run(plan).stdout.splitlines()
    assert lines[1].split()[:2] == ["0.1.2", "Review"]
    assert lines[2].split()[:2] == ["0.2.0", "Waiting"]
    releases[1]["receipt"] = "v0.2.0@abcdef1"
    save(plan, "releases", releases)
    assert run(plan).returncode


def test_guide_navigation() -> None:
    skill = ROOT / ".agents/skills/repo-clarity/SKILL.md"
    guides = [
        ROOT / name
        for name in ("engineering/README.md", "engineering/roadmap/README.md", "AGENTS.md")
    ]
    for page in guides:
        text = re.sub(
            r"<!-- devloop:begin .*?<!-- devloop:end .*?-->", "", page.read_text(), flags=re.S
        )
        local = {
            (page.parent / link).resolve()
            for link in re.findall(r"\]\(([^)#]+)", text)
            if "://" not in link
        }
        assert skill in local, page
        for path in local:
            assert path.exists(), path
    name = skill.parent.name
    assert f"name: {name}" in skill.read_text().split("---", 2)[1].splitlines()
    assert f"${name}" in (skill.parent / "agents/openai.yaml").read_text()
    guide = (ROOT / "engineering/README.md").read_text()
    assert "](roadmap/README.md)" in guide
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    for folder in config["tool"]["pytest"]["ini_options"]["testpaths"]:
        assert f"(../{folder}/)" in guide
    for package in (ROOT / "packages").glob("ml_*"):
        assert f"packages/{package.name}/src/{package.name}/" in guide


def check_installation_route(roadmap: str) -> None:
    """Use the designated guide in the repository README, independent of candidate builds."""
    root = (ROOT / "README.md").read_text()
    routes = re.findall(r"\[(Install and verify ML Framework [^\]]+)\]\(([^)]+)\)", root)
    assert len(routes) == 1
    title, destination = routes[0]
    guide = ROOT / destination
    assert guide.read_text().splitlines()[0] == f"# {title}"

    sections = re.findall(r"^## Current installation\n(.*?)(?=^## |\Z)", roadmap, re.M | re.S)
    assert len(sections) == 1, "Keep one current installation section"
    expected = guide.relative_to(ROOT / "engineering/roadmap", walk_up=True).as_posix()
    link = f"[{title}]({expected})"
    body = sections[0].strip()
    assert body.startswith(link) and re.fullmatch(r"[A-Za-z0-9., \n]+", body[len(link) :]), (
        "The installation route must match the designated stable guide"
    )


def test_current_installation_and_historical_decisions() -> None:
    roadmap = (ROOT / "engineering/roadmap/README.md").read_text()
    check_installation_route(roadmap)
    assert "## Current decisions" not in roadmap
    history = roadmap.split("## Historical decisions for 1.0\n", 1)[1].split("\n## ", 1)[0]
    assert "1.0.0 is retired" in history and "](stable.md)" in history


@pytest.mark.parametrize(
    "retired",
    [
        "stable.md",
        "enhancements/stable.md",
        "https://github.com/Jon-275/ml-framework/releases/tag/v1.0.0",
        "https://github.com/Jon-275/ml-framework/releases/tag/v1.1.0",
    ],
)
def test_retired_installation_link_is_rejected(retired: str) -> None:
    """Even a valid local policy link is the wrong destination for installation."""
    roadmap = (ROOT / "engineering/roadmap/README.md").read_text()
    check_installation_route(roadmap)
    before, section = roadmap.split("## Current installation\n")
    changed = re.sub(r"\]\([^)]+\)", f"]({retired})", section, count=1)
    with pytest.raises(AssertionError, match="designated stable guide"):
        check_installation_route(before + "## Current installation\n" + changed)


@pytest.mark.parametrize("reopen", ["M06c", "M08c"])
def test_automated_acceptance_and_release(plan: Path, reopen: str) -> None:
    """Keep engineering prerequisites and publication receipts independently enforceable."""
    tasks = rows(plan, "tasks")
    index = {t["id"]: t for t in tasks}
    for key in ("M06c", "M08c"):
        assert index[key]["proof"] == "local"
    for task in tasks:
        if task["version"] in {"0.1.2", "0.2.0", "0.3.0", "0.4.0"} or task["id"] in {
            "M13a",
            "M13b",
            "M14a",
            "M25a",
        }:
            task.update(status="Done", evidence=task["proof"] + "@abcdef1")
    index["M19d"].update(status="Held", evidence="", hold="Waiting for targets")
    save(plan, "tasks", tasks)
    ready = run(plan, "--ready")
    assert ready.returncode == 0
    targets = {"M14b", "M25b", "M21a"}
    assert targets <= {line.split()[2] for line in ready.stdout.splitlines()}
    assert run(plan).stdout.splitlines()[3].split()[:3] == ["0.3.0", "Waiting", "13/13"]
    index["M19d"].update(status="Done", evidence="review@abcdef1", hold="")
    releases = rows(plan, "releases")
    for release in releases[:3]:
        release["receipt"] = "v" + release["version"] + "@abcdef1"
    save(plan, "releases", releases)
    save(plan, "tasks", tasks)
    assert run(plan, "--check").returncode == 0
    index[reopen].update(status="Planned", evidence="")
    save(plan, "tasks", tasks)
    assert run(plan, "--check").returncode != 0
    releases[2]["receipt"] = ""
    save(plan, "releases", releases)
    ready = run(plan, "--ready")
    assert ready.returncode == 0
    available = {line.split()[2] for line in ready.stdout.splitlines()}
    assert reopen in available
    assert targets & available == (set() if reopen == "M08c" else targets)


@pytest.mark.parametrize("application", ["M25c", "M26c", "M27c"])
def test_application_decisions_unlock_installation_only(plan: Path, application: str) -> None:
    """Use owner decisions for the three dependencies and keep release checks separate."""
    original = {t["id"]: t for t in rows(ROOT, "tasks")}
    record = original[application]
    assert record["proof"] == "review"
    assert record["evidence"] == "review@docs/roadmap/pilots.md"
    assert record["status"] == "Done" and not record["hold"]
    tasks = rows(plan, "tasks")
    for task in tasks:
        if task["id"] not in {"M28c", "M24c", "M28d"}:
            task.update(status="Done", evidence=task["proof"] + "@abcdef1")
    save(plan, "tasks", tasks)
    result = run(plan, "--ready")
    assert result.returncode == 0
    assert [line.split()[2] for line in result.stdout.splitlines()] == ["M28c"]
    next(t for t in tasks if t["id"] == application).update(status="Planned", evidence="")
    save(plan, "tasks", tasks)
    assert "M28c" not in run(plan, "--ready").stdout


@pytest.fixture
def consolidated(plan: Path) -> Path:
    """Build a private register independently of the real release receipt."""
    tasks = rows(plan, "tasks")
    for task in tasks:
        task.update(status="Done", evidence=task["proof"] + "@abcdef1")
    save(plan, "tasks", tasks)
    releases = rows(plan, "releases")
    for stage in releases[:-1]:
        stage["included_in"] = "1.0.0"
    releases[-1].update(included_in="", receipt="v1.0.0@ef80989fa6c68e02eb1071ba31c87224e9641c9a")
    save(plan, "releases", releases)
    return plan


def test_one_consolidated_publication(consolidated: Path) -> None:
    result = run(consolidated)
    assert result.returncode == 0 and result.stdout == run(consolidated).stdout
    lines = result.stdout.splitlines()
    assert len(lines) == 11 and lines[0].startswith("81/81 done")
    assert all("Included in 1.0.0" in row for row in lines[1:10])
    assert lines[-1].split()[:2] == ["1.0.0", "Recorded"]


@pytest.mark.parametrize(
    ("index", "field", "value"),
    [
        (0, "included_in", ""),
        (8, "included_in", "PRIVATE"),
        (2, "included_in", "0.4.0"),
        (-1, "included_in", "1.0.0"),
        (0, "receipt", "v0.1.2@abcdef1"),
        (3, "ci_seconds", "42"),
        (0, "rounds", "1"),
        (-1, "rounds", "-1"),
        (-1, "receipt", ""),
        (-1, "receipt", "v1.0.0@ef80989"),
        (-1, "receipt", "v1.0.0@" + "a" * 40),
        (-1, "receipt", "v0.9.0@" + "a" * 40),
    ],
)
def test_reject_mixed_releases(consolidated: Path, index: int, field: str, value: str) -> None:
    releases = rows(consolidated, "releases")
    releases[index][field] = value
    save(consolidated, "releases", releases)
    result = run(consolidated)
    assert result.returncode and not result.stdout
    assert "releases" in result.stderr and "PRIVATE" not in result.stderr


@pytest.mark.parametrize("key", ["M06c", "M28d"])
def test_inclusion_requires_completed_work(consolidated: Path, key: str) -> None:
    tasks = rows(consolidated, "tasks")
    next(t for t in tasks if t["id"] == key).update(status="Planned", evidence="")
    save(consolidated, "tasks", tasks)
    result = run(consolidated)
    assert result.returncode and not result.stdout and "releases" in result.stderr


def test_real_publication_record() -> None:
    """Only the reviewed release has a receipt or attributable CI usage."""
    releases = rows(ROOT, "releases")
    assert len(releases) == 10
    for stage in releases[:-1]:
        assert stage["included_in"] == "1.0.0"
        assert not any(stage[k] for k in ("receipt", "ci_seconds", "rounds"))
    final = releases[-1]
    assert final["receipt"] == "v1.0.0@ef80989fa6c68e02eb1071ba31c87224e9641c9a"
    assert not final["included_in"] and final["ci_seconds"] == "714" and final["rounds"] == "1"
    result = run(ROOT)
    assert result.returncode == 0
    assert result.stdout.count("Included in 1.0.0") == 9
    assert result.stdout.count("Recorded") == 1 and "81/81 done" in result.stdout


@pytest.mark.parametrize(
    "extra",
    [
        "[Retired][old]\n\n[old]: stable.md",
        "<https://example.org/v1.0.0>",
        "https://example.org/v1.0.0",
    ],
)
def test_extra_active_installation_links_are_rejected(extra: str) -> None:
    """A second link must not evade the inline check through alternate markup."""
    page = (ROOT / "engineering/roadmap/README.md").read_text()
    with pytest.raises(AssertionError, match="designated stable guide"):
        check_installation_route(page.replace("Follow the guide", extra + "\nFollow the guide"))


def test_roadmap_links_only_to_available_release_downloads() -> None:
    """Keep historical evidence readable after earlier GitHub downloads retire."""
    roadmap = ROOT / "engineering/roadmap"
    release_url = "https://github.com/Jon-275/ml-framework/releases/tag/"
    linked = {
        url
        for page in [*roadmap.rglob("*.md"), *(ROOT / "docs").rglob("*.md")]
        for url in re.findall(
            r"https://github\.com/Jon-275/ml-framework/releases/tag/v[\d.]+", page.read_text()
        )
    }
    assert linked == {release_url + "v1.4.0"}
