"""Exercise private test projects only. No interactive client is started."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

NAMES = {
    "ml-design",
    "ml-check-data",
    "ml-run",
    "ml-score",
    "ml-analyze",
    "ml-compare",
    "ml-report",
    "ml-monitor",
    "ml-verify",
}


def snapshot(project: Path) -> dict[str, bytes]:
    """Read every committed file and any uncollected transaction bytes."""
    return {
        p.relative_to(project).as_posix(): p.read_bytes() for p in project.rglob("*") if p.is_file()
    }


@settings(max_examples=12, deadline=None)
@given(
    st.lists(
        st.tuples(st.sampled_from(["codex", "claude", "app", "agy"]), st.booleans(), st.booleans()),
        min_size=2,
        max_size=7,
    )
)
def test_membership(actions: list[tuple[str, bool, bool]]) -> None:
    """Reconcile physical contents with the independently tracked live consumers."""
    from ml_delivery import skill_distribution as dist

    with TemporaryDirectory() as temp, pytest.MonkeyPatch.context() as patch:
        patch.setenv("HOME", temp)
        project = Path(temp).resolve() / "project"
        project.mkdir()
        expected: set[str] = set()
        for host, remove, interrupt in actions:
            before = snapshot(project)
            proposal = dist.plan(project, [host], remove=remove)
            assert before == snapshot(project)
            if interrupt and proposal["changes"]:
                with patch.context() as p:

                    def fail(source: Path, target: Path) -> None:
                        """Interrupt immediately after the first live rename."""
                        source.rename(target)
                        raise OSError("stop")

                    p.setattr(dist, "_move", fail)
                    with pytest.raises(OSError):
                        dist.apply(project, proposal["plan_id"])
                assert snapshot(project) == before
            dist.apply(project, proposal["plan_id"])
            if remove:
                expected.discard(host)
            else:
                expected.add(host)
            assert dist.verify(project)["hosts"] == sorted(expected)
            for folder, enabled in (
                (".agents", bool(expected - {"claude"})),
                (".claude", "claude" in expected),
            ):
                visible = {p.parent.name for p in (project / folder).glob("skills/*/SKILL.md")}
                assert visible == (NAMES if enabled else set())


def test_host_dist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Protect managed targets, personal names and prior bytes across an upgrade."""
    from ml_delivery import skill_distribution as dist

    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "project"
    managed = root / ".devloop/manifest.json"
    managed.parent.mkdir(parents=True)
    target = ".agents/skills/ml-run/SKILL.md"
    managed.write_text(json.dumps({"files": [target]}))
    with pytest.raises(ValueError, match="managed"):
        dist.plan(root, ["codex"])
    managed.write_text(json.dumps({"files": [".agents/skills/council-build/SKILL.md"]}))
    personal = tmp_path / ".codex/skills/ML-Run"
    personal.mkdir(parents=True)
    with pytest.raises(ValueError, match="collision"):
        dist.plan(root, ["codex"])
    personal.rmdir()
    assert snapshot(root) == {".devloop/manifest.json": managed.read_bytes()}
    initial = dist.plan(root, ["codex", "antigravity"])
    assert len(initial["changes"]) == 18
    dist.apply(root, initial["plan_id"])
    before = snapshot(root)
    assert dist.verify(root)["hosts"] == ["agy", "app", "codex"]
    assert b"](references/contract.md)" in before[target]
    assert dist.plan(root, ["codex"])["changes"] == {}
    assert dist.verify(root)["qualified"] is False
    original = dist._catalog()
    current = dist.VERSION
    upgraded = {name: data + b"\n" for name, data in original[current].items()}
    monkeypatch.setattr(dist, "_catalog", lambda: {**original, "0.6.0": upgraded})
    update = dist.plan(root, ["codex"], version="0.6.0")
    for stop in range(1, 19):
        with monkeypatch.context() as patch:
            interrupt(patch, stop)
            with pytest.raises(OSError, match="stop"):
                dist.apply(root, update["plan_id"])
        assert snapshot(root) == before
    with monkeypatch.context() as patch:
        interrupt(patch, 2, crash=True)
        with pytest.raises(KeyboardInterrupt):
            dist.apply(root, update["plan_id"])
    with pytest.raises(ValueError, match="pending"):
        dist.verify(root)
    assert dist.apply(root, update["plan_id"])["state"] == "restored"
    assert snapshot(root) == before
    with monkeypatch.context() as patch:
        interrupt(patch, 19, crash=True)
        with pytest.raises(KeyboardInterrupt):
            dist.apply(root, update["plan_id"])
    assert dist.apply(root, update["plan_id"])["state"] == "committed"
    assert dist.verify(root)["version"] == "0.6.0"
    dist.apply(root, dist.plan(root, ["codex"], version=current)["plan_id"])
    assert snapshot(root) == before
    dist.apply(root, dist.plan(root, ["codex"], remove=True)["plan_id"])
    assert (root / target).exists()
    dist.apply(root, dist.plan(root, ["antigravity"], remove=True)["plan_id"])
    assert not (root / target).exists()
    assert managed.read_bytes() == before[".devloop/manifest.json"]


def interrupt(patch: pytest.MonkeyPatch, stop: int, crash: bool = False) -> None:
    """Use a real rename before injecting a recoverable fault or process interruption."""
    from ml_delivery import skill_distribution as dist

    moves = 0

    def move(source: Path, target: Path) -> None:
        """Stop once, preserving the intermediate on-disk state."""
        nonlocal moves
        source.rename(target)
        moves += 1
        if moves == stop:
            if crash:
                raise KeyboardInterrupt
            raise OSError("stop")

    patch.setattr(dist, "_move", move)


@pytest.mark.parametrize("fault", ["link", "unknown", "case", "edited", "extra", "receipt"])
def test_refuse_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    """Changes since the plan invalidate it and leave unrelated bytes intact."""
    from ml_delivery import skill_distribution as dist

    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "project"
    root.mkdir()
    proposal = dist.plan(root, ["codex"])
    target = root / ".agents/skills/ml-design"
    if fault == "link":
        (root / ".agents").symlink_to(tmp_path / "missing")
    elif fault in {"case", "unknown"}:
        target.with_name("ML-Design" if fault == "case" else "ml-design").mkdir(parents=True)
    else:
        dist.apply(root, proposal["plan_id"])
        proposal = dist.plan(root, ["codex"], remove=True)
        if fault == "receipt":
            (root / ".ml-skills/receipt.json").write_text('{"hosts":["codex"]}')
        else:
            (target / ("SKILL.md" if fault == "edited" else "extra")).write_text("private")
    before = snapshot(root)
    with pytest.raises(ValueError):
        dist.apply(root, proposal["plan_id"])
    assert snapshot(root) == before


def test_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Hold one project lock across inspection and installation."""
    from ml_delivery import skill_distribution as dist

    monkeypatch.setenv("HOME", str(tmp_path))
    project = tmp_path / "project"
    project.mkdir()
    proposal = dist.plan(project, ["claude"])
    ready, done = Event(), Event()

    def hold() -> None:
        """Act as a second cooperating writer."""
        with dist._lock(project):
            ready.set()
            assert done.wait(timeout=10)

    with ThreadPoolExecutor() as pool:
        worker = pool.submit(hold)
        assert ready.wait(timeout=10)
        try:
            with pytest.raises(BlockingIOError):
                dist.apply(project, proposal["plan_id"])
        finally:
            done.set()
        worker.result()
    assert not snapshot(project)


def test_console(tmp_path: Path) -> None:
    """Use the actual console entry point with a clean home and private project."""
    project = tmp_path / "project"
    project.mkdir()

    def run(verb: str, *arguments: str) -> dict[str, str]:
        """Observe only the local distribution receipt."""
        result = subprocess.run(
            [Path(sys.executable).with_name("ml-skills"), verb, "--project", project, *arguments],
            env={**os.environ, "HOME": str(tmp_path)},
            capture_output=True,
            timeout=10,
            check=True,
        )
        assert not result.stderr and str(tmp_path).encode() not in result.stdout
        return dict(json.loads(result.stdout))

    proposal = run("plan", "--hosts", "codex,claude,antigravity")
    assert not snapshot(project)
    run("apply", "--plan-id", proposal["plan_id"])
    assert run("verify")["state"] == "verified"


def test_missing_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Losing a receipt must not make occupied names look clean."""
    from ml_delivery import skill_distribution as dist

    monkeypatch.setenv("HOME", str(tmp_path))
    project = tmp_path / "project"
    project.mkdir()
    proposal = dist.plan(project, ["codex"])
    dist.apply(project, proposal["plan_id"])
    (project / ".ml-skills/receipt.json").unlink()
    with pytest.raises(ValueError, match="unowned"):
        dist.verify(project)


def test_preserve_edit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never undo a local edit made after a worker stopped mid-installation."""
    from ml_delivery import skill_distribution as dist

    monkeypatch.setenv("HOME", str(tmp_path))
    project = tmp_path / "project"
    project.mkdir()
    proposal = dist.plan(project, ["codex"])
    with monkeypatch.context() as patch:
        interrupt(patch, 1, crash=True)
        with pytest.raises(KeyboardInterrupt):
            dist.apply(project, proposal["plan_id"])
    item = next(project.glob(".agents/skills/*/SKILL.md"))
    item.write_text("preserve this change")
    before = snapshot(project)
    with pytest.raises(ValueError):
        dist.apply(project, proposal["plan_id"])
    assert snapshot(project) == before


def test_reviewed_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A changed description or new host permission requires package review."""
    from ml_delivery import skill_distribution as dist

    catalog = dist._catalog()[dist.VERSION]
    assert len(catalog) == 2 * len(NAMES)
    for name in NAMES:
        template = catalog[name + "/SKILL.md"]
        assert b"\r" not in template
        header = template.split(b"---\n")[1].splitlines()
        assert len(header) == 2 and header[0] == f"name: {name}".encode()
        assert header[1].startswith(b"description:")
        if name in ("ml-run", "ml-report", "ml-verify"):
            assert b"Stop without calling a tool." in dist._catalog()["0.2.0"][name + "/SKILL.md"]
            assert b"restricted" in template
        elif name in ("ml-score", "ml-compare", "ml-analyze"):
            assert b"Stop without calling a tool." in dist._catalog()["0.3.0"][name + "/SKILL.md"]
            assert b"restricted" in template
        elif name == "ml-monitor":
            assert b"Stop without calling a tool." in dist._catalog()["0.4.0"][name + "/SKILL.md"]
            assert b"restricted" in template
        elif name not in ("ml-design", "ml-check-data"):
            assert b"Stop without calling a tool." in template
    fake = tmp_path / "analyst_skills/ml-run"
    fake.mkdir(parents=True)
    (fake / "SKILL.md.in").write_text("---\nname: ml-run\nallowed-tools: Bash\n---")
    monkeypatch.setattr(dist, "__file__", str(tmp_path / "skill_distribution.py"))
    with pytest.raises(ValueError, match="Unreviewed"):
        dist._catalog()


@pytest.mark.parametrize(("prior", "other"), [("codex", "claude"), ("claude", "codex")])
@pytest.mark.parametrize("receipt_lost", [True, False])
def test_shared_ownership_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prior: str, other: str, receipt_lost: bool
) -> None:
    """A conflict in either physical layout blocks a new plan and a stale plan."""
    from ml_delivery import skill_distribution as dist

    monkeypatch.setenv("HOME", str(tmp_path))
    project = tmp_path / "project"
    project.mkdir()
    stale = dist.plan(project, [other])
    if receipt_lost:
        dist.apply(project, dist.plan(project, [prior])["plan_id"])
        assert dist.verify(project)["state"] == "verified"
        (project / ".ml-skills/receipt.json").unlink()
    else:
        folder = ".agents" if prior == "codex" else ".claude"
        item = project / folder / "skills/ml-design/SKILL.md"
        item.parent.mkdir(parents=True)
        item.write_bytes(b"local")
    before = snapshot(project), set(project.rglob("*"))
    with pytest.raises(ValueError, match="unowned"):
        dist.plan(project, [other])
    assert (snapshot(project), set(project.rglob("*"))) == before
    with pytest.raises(ValueError, match="unowned"):
        dist.apply(project, stale["plan_id"])
    assert (snapshot(project), set(project.rglob("*"))) == before
    with pytest.raises(ValueError, match="unowned"):
        dist.verify(project)
    assert (snapshot(project), set(project.rglob("*"))) == before


def test_initial_interruption_across_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recover a first install without substituting a newly packaged default version."""
    from ml_delivery import skill_distribution as dist

    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "project"
    root.mkdir()
    with monkeypatch.context() as old:
        old.setattr(dist, "VERSION", "0.1.0")
        initial = dist.plan(root, ["codex"])
        interrupt(old, 1, crash=True)
        with pytest.raises(KeyboardInterrupt):
            dist.apply(root, initial["plan_id"])
    assert dist.apply(root, initial["plan_id"])["state"] == "restored"
    assert dist.verify(root)["state"] == "absent"
    assert not snapshot(root)
    install = dist.plan(root, ["codex"])
    dist.apply(root, install["plan_id"])
    uninstall = dist.plan(root, ["codex"], remove=True)
    with monkeypatch.context() as fault:
        interrupt(fault, 1, crash=True)
        with pytest.raises(KeyboardInterrupt):
            dist.apply(root, uninstall["plan_id"])
    (root / ".ml-skills" / "receipt.json").unlink()
    before = snapshot(root)
    with pytest.raises(ValueError, match="receipt"):
        dist.apply(root, uninstall["plan_id"])
    assert snapshot(root) == before
