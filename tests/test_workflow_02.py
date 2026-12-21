"""Keep four client observations independent from skill and model qualification."""

import json
import os
import sys
from pathlib import Path

import pytest


def executable(directory: Path, name: str) -> Path:
    """Any execution of a fixture binary would leave a marker."""
    directory.mkdir(exist_ok=True)
    target = directory / name
    target.write_text('#!/bin/sh\necho launched > "$0.launched"\n')
    target.chmod(0o700)
    return target


def test_host(tmp_path: Path) -> None:
    """An agy or Gemini executable cannot supply evidence for the App."""
    from scripts.check_workflow_hosts import inventory

    project, home, tools, apps = (tmp_path / name for name in ("project", "home", "bin", "apps"))
    for name in ("codex", "claude", "agy", "gemini"):
        executable(tools, name)
    for path in (
        project / ".agents/skills/ml-design",
        home / ".codex/skills/ML-Design",
        project / ".claude/skills/ml-run",
        home / ".gemini/antigravity-cli/skills/ml-design",
        home / ".agents/skills/private-label",
    ):
        path.mkdir(parents=True)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    report = inventory(project, home, str(tools), (apps,), {"codex": "0.1.0-alpha.5.1"})
    hosts = report["hosts"]
    assert list(hosts) == ["codex", "claude", "app", "agy"]
    assert [row["status"] for row in hosts.values()] == [
        "discovered",
        "discovered",
        "missing",
        "discovered",
    ]
    assert hosts["codex"]["version"] == "0.1.0-alpha.5.1"
    assert hosts["codex"]["version_source"] == "operator_reported"
    assert hosts["claude"]["version"] is None
    assert hosts["codex"]["duplicates"] == {"ml-design": ["project.agents", "home.codex"]}
    assert hosts["agy"]["duplicates"] == {"ml-design": ["project.agents", "home.agy"]}
    assert hosts["app"]["duplicates"] == hosts["claude"]["duplicates"] == {}
    assert hosts["claude"]["occupied"] == {"ml-run": ["project.claude"]}
    assert all(
        row["qualification"] == "unqualified"
        and row["model_id"] is None
        and row["model_version"] is None
        and "model_unverified" in row["blockers"]
        for row in hosts.values()
    )
    assert str(tmp_path) not in json.dumps(report) and "private-label" not in json.dumps(report)
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    # The reverse case also matters. An app bundle cannot stand in for agy.
    (apps / "Antigravity.app").mkdir(parents=True)
    for name in ("codex", "claude", "agy"):
        (tools / name).unlink()
    app_only = inventory(project, home, str(tools), (apps,))["hosts"]
    assert [row["status"] for row in app_only.values()] == [
        "missing",
        "missing",
        "discovered",
        "missing",
    ]
    for remove_gemini in (False, True):
        if remove_gemini:
            (tools / "gemini").unlink()
        missing = inventory(project, home, str(tools), ())["hosts"]
        assert all(row["status"] == "missing" for row in missing.values())


def test_incomplete_scopes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Scope errors and links stay explicit, without exposing paths or errors."""
    from scripts.check_workflow_hosts import inventory

    project, home = tmp_path / "project", tmp_path / "home"
    (home / ".agents/skills/ml-score").mkdir(parents=True)
    project.mkdir()
    (project / ".agents").symlink_to(home / ".agents")
    scan = Path.iterdir

    def refused(path: Path) -> object:
        """Inject a denial even under a privileged test runner."""
        if path == home / ".agents/skills":
            raise PermissionError("private-label")
        return scan(path)

    monkeypatch.setattr(Path, "iterdir", refused)
    report = inventory(project, home, "", ())
    assert report["scopes"]["project.agents"] == "linked"
    assert report["scopes"]["home.agents"] == "unreadable"
    assert report["scopes"]["home.codex"] == "missing"
    assert "scope_incomplete" in report["hosts"]["codex"]["blockers"]
    assert not report["hosts"]["codex"]["occupied"]
    assert "private-label" not in json.dumps(report)


def test_candidates(tmp_path: Path) -> None:
    """Preserve ambiguity without choosing a binary or using stale versions."""
    from scripts.check_workflow_hosts import inventory

    first, second = tmp_path / "first", tmp_path / "second"
    executable(first, "codex")
    executable(second, "codex")
    executable(first, "agy").chmod(0o600)
    (first / "claude").symlink_to(executable(second, "claude"))
    search = os.pathsep.join(("", ".", str(first), str(first), str(second)))
    report = inventory(tmp_path, tmp_path, search, (), {"codex": "1.0.0"})
    assert report["ignored_path_entries"] == 2
    hosts = report["hosts"]
    assert hosts["codex"]["status"] == "ambiguous"
    assert hosts["codex"]["candidates"] == 2
    assert hosts["codex"]["version"] is None
    assert hosts["claude"]["candidates"] == 1
    assert hosts["agy"]["status"] == "missing"
    assert hosts["agy"]["rejected"] == 1
    (second / "agy").symlink_to(second / "agy")
    incomplete = inventory(tmp_path, tmp_path, search, ())["hosts"]["agy"]
    assert incomplete["status"] == "incomplete" and incomplete["errors"] == 1
    with pytest.raises(ValueError, match="Invalid version evidence"):
        inventory(tmp_path, tmp_path, search, (), {"claude": "1.0.0\nprivate-label"})


def test_inventory_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Print one redacted JSON observation per call without launching any client."""
    from scripts.check_workflow_hosts import main

    executable(tmp_path, "agy")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["check_workflow_hosts", "--agy-version", "1.5.16"])
    results = []
    for _ in range(2):
        main()
        captured = capsys.readouterr()
        assert not captured.err and str(tmp_path) not in captured.out
        result = json.loads(captured.out)
        assert result.pop("observed_at") and result["os"]
        assert result["hosts"]["agy"]["version"] == "1.5.16"
        results.append(result)
    assert results[0] == results[1]
    assert not (tmp_path / "agy.launched").exists()
