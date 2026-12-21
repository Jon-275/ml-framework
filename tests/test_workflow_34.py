"""Adopt only the same complete authorized presentation after an interrupted publication."""

import json
import sys
from hashlib import sha256
from pathlib import Path

import pytest


def test_report_only(tmp_path: Path) -> None:
    """Exercise the identical subprocess race used in installed profiles."""
    from scripts.check_reporting import exercise

    exercise(tmp_path, Path(sys.executable), Path(sys.executable), isolated=False)


@pytest.mark.parametrize(
    "change",
    ["expiry", "workspace", "run_id", "analysis_id", "receipt", "purpose", "revoked", "output"],
)
def test_pinned_authority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], change: str
) -> None:
    """Never reach a private store or publish without the exact current operator grant."""
    from ml_reporting.cli import main
    from scripts.check_reporting import provision

    env, args = provision(tmp_path)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    index = Path(env["ML_REPORT_GRANT"])
    data = json.loads(index.read_bytes())
    data[change] = {"expiry": 0, "revoked": True, "output": str(index.parent)}.get(
        change, "PRIVATE"
    )
    index.chmod(0o600)
    index.write_text(json.dumps(data))
    index.chmod(0o400)
    monkeypatch.setenv("ML_REPORT_GRANT_SHA256", sha256(index.read_bytes()).hexdigest())
    assert main(args) == 2
    result = capsys.readouterr()
    assert (
        not result.out and "PRIVATE" not in result.err and json.loads(result.err)["kind"] == "error"
    )
    assert not list((tmp_path / "workflow-data/presentations").iterdir())


def test_revoke_during_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Recheck the detached grant just before atomic publication."""
    from ml_reporting import _local
    from ml_reporting.cli import main
    from scripts.check_reporting import provision

    env, args = provision(tmp_path)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    create = _local.create

    def revoke(fd: int, name: str, data: bytes) -> None:
        create(fd, name, data)
        if name == "manifest.json":
            Path(env["ML_REPORT_GRANT"]).unlink()

    monkeypatch.setattr(_local, "create", revoke)
    assert main(args) == 2
    assert not list((tmp_path / "workflow-data/presentations").glob("report-*"))
    assert not capsys.readouterr().out
