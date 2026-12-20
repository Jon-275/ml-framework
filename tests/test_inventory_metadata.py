"""Use only reviewed identity fields from installed distribution metadata."""

import json
import sys
from contextlib import closing
from importlib import metadata
from pathlib import Path
from unittest.mock import patch

import pytest
from ml_adapters.run_inventory import capture_inventory, reviewed_lock
from ml_contracts.sqlite import connect_sqlite
from ml_delivery.execution import Execution, RunIdentity


def package(root: Path, slot: int, fields: str) -> metadata.Distribution:
    """Put a local synthetic distribution beside a private direct URL."""
    folder = root / f"fixture{slot}-1.dist-info"
    folder.mkdir()
    (folder / "METADATA").write_text(fields + "\nSummary: PRIVATE\n", encoding="utf-8")
    (folder / "direct_url.json").write_text('{"url":"file:///PRIVATE"}', encoding="utf-8")
    return metadata.Distribution.at(folder)


def test_only_approved_fields_survive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Lock is opt-in, scoped and independent of environment variables or CWD."""
    monkeypatch.setenv("PRIVATE", "PRIVATE")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "uv.lock").write_text("PRIVATE", encoding="utf-8")
    packages = [
        package(tmp_path, 0, "Name: Z._One\nVersion: 2.1.post0"),
        package(tmp_path, 1, "Name: A\nVersion: 1.2rc1"),
    ]
    with patch.object(metadata, "distributions", return_value=packages):
        before = capture_inventory()
        with reviewed_lock("a" * 64):
            pinned = capture_inventory()
        packages.reverse()
        assert capture_inventory() == before
        assert before.lock_sha256 is None
        assert pinned.lock_sha256 == "a" * 64
        assert before.distributions == (("a", "1.2rc1"), ("z-one", "2.1.post0"))
        assert before.platform == sys.platform
        assert before.implementation == sys.implementation.name
        assert before.python and before.machine
        assert "PRIVATE" not in before.model_dump_json()
        with pytest.raises(ValueError, match="lock"), reviewed_lock("PRIVATE"):
            pytest.fail("invalid lock accepted")


@pytest.mark.parametrize(
    "bad",
    [
        "Name: z.one\nVersion: 1",
        "Name: Z_ONE\nVersion: 2",
        "Name: PRIVATE/path\nVersion: 1",
        "Name: pkg\nVersion: https://PRIVATE@example.test",
        "Name: pkg\nVersion: PRIVATE",
        "Name: pkg\nVersion: 1\nVersion: 2",
        "Name: pkg\nName: PRIVATE\nVersion: 1",
        "Name: pkg",
        "Version: 1",
    ],
)
def test_ambiguous_inventory_prevents_commit(tmp_path: Path, bad: str) -> None:
    """Fail closed without a success, partial inventory, or metadata in diagnostics."""
    packages = [
        package(tmp_path, 0, "Name: Z-One\nVersion: 1"),
        package(tmp_path, 1, bad),
    ]
    identity = RunIdentity(run_id="trial", snapshot_id="snap")
    with (
        patch.object(metadata, "distributions", return_value=packages),
        pytest.raises(ValueError, match="inventory") as error,
        Execution(tmp_path, identity, {"runtime": "a" * 64}) as work,
    ):
        work.finish(identity)
    assert "PRIVATE" not in str(error.value)
    status = work.journal.status("trial")
    assert status["state"] == "failed"
    assert "PRIVATE" not in json.dumps(status)
    with closing(connect_sqlite(work.journal.database, read_only=True)) as db:
        assert not db.execute("SELECT 1 FROM sqlite_schema WHERE name='run_inventories'").fetchall()


def test_empty_and_unreadable_inventories_are_withheld() -> None:
    """Neither an empty enumeration nor a read error can certify an environment."""
    with (
        patch.object(metadata, "distributions", return_value=[]),
        pytest.raises(ValueError, match="inventory"),
    ):
        capture_inventory()
    with (
        patch.object(metadata, "distributions", side_effect=OSError("PRIVATE")),
        pytest.raises(ValueError, match="inventory") as error,
    ):
        capture_inventory()
    assert "PRIVATE" not in str(error.value)
