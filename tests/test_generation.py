"""Guard the stopped backup and qualify the installed upgrade before execution."""

from pathlib import Path

import pytest
from scripts.check_generation import copy_stopped, fingerprint


def test_changed_generation(tmp_path: Path) -> None:
    """Refuse a lost result, changed content, extra file or linked evidence."""
    saved = tmp_path / "prior"
    saved.mkdir()
    item = saved / "run"
    item.write_bytes(b"sealed")
    old = fingerprint(saved)
    fresh = tmp_path / "restore"
    copy_stopped(saved, fresh, old)
    assert fingerprint(fresh) == old
    item.write_bytes(b"edited")
    with pytest.raises(ValueError):
        copy_stopped(saved, tmp_path / "changed", old)
    item.unlink()
    with pytest.raises(ValueError):
        copy_stopped(saved, tmp_path / "lost", old)
    item.write_bytes(b"sealed")
    extra = saved / "extra"
    extra.touch()
    with pytest.raises(ValueError):
        copy_stopped(saved, tmp_path / "extra", old)
    extra.unlink()
    item.unlink()
    item.symlink_to(fresh / "run")
    with pytest.raises(ValueError):
        fingerprint(saved)
    with pytest.raises(FileExistsError):
        copy_stopped(fresh, fresh, old)
