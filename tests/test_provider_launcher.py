"""Validate console launchers generated outside site-packages on installation."""

import base64
import sysconfig
from hashlib import sha256
from pathlib import Path

import pytest
from ml_framework.provider_identity import _measure


def test_installed_launcher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the exact declared, verified launcher may live outside the import tree."""
    root = tmp_path.resolve() / "lib" / "site-packages"
    folder = root / "provider-1.dist-info"
    folder.mkdir(parents=True)
    scripts = tmp_path.resolve() / "bin"
    scripts.mkdir()
    paths = dict(purelib=str(root), platlib=str(root), scripts=str(scripts))
    monkeypatch.setattr(sysconfig, "get_paths", lambda: paths)
    target = root / "provider.py"
    target.write_bytes(b"pass")
    entry = folder / "entry_points.txt"
    entry.write_text("[console_scripts]\nmy-command = provider:main\n")
    script = scripts / "my-command"
    record = folder / "RECORD"

    def row(name: str) -> str:
        data = (root / name).read_bytes()
        digest = base64.urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
        return f"{name},sha256={digest},{len(data)}\n"

    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path.resolve(), target_is_directory=True)
    paths["scripts"] = str(alias / "bin")
    payload = row("provider.py")
    record.write_text(payload)
    before = _measure(folder)
    launcher = "../../bin/my-command"
    metadata = entry.relative_to(root).as_posix()
    for shebang in ("python", "other-python"):
        script.write_text(f"#!{shebang}\n")
        valid = row(launcher) + payload + row(metadata)
        record.write_text(valid)
        assert _measure(folder) == before
    for bad in (
        valid + row(launcher),
        valid.replace(launcher, "../bin/my-command"),
        valid.replace(launcher, "../../bin/./my-command"),
        valid.replace(launcher, "../../bin/other"),
        valid.replace(launcher, "/bin/my-command"),
        valid.replace(row(metadata), ""),
        valid.replace("sha256=", "sha256=bad", 1),
        valid.replace(f",{script.stat().st_size}\n", ",0\n", 1),
    ):
        record.write_text(bad)
        with pytest.raises(ValueError):
            _measure(folder)
    record.write_text(valid)
    paths["platlib"] = paths["purelib"] = str(tmp_path)
    with pytest.raises(ValueError):
        _measure(folder)
    paths["platlib"] = str(root)
    script.write_bytes(b"changed")
    with pytest.raises(ValueError):
        _measure(folder)
    script.unlink()
    script.symlink_to(target)
    record.write_text(row(launcher) + payload + row(metadata))
    with pytest.raises(ValueError):
        _measure(folder)
    script.unlink()
    script.write_bytes(b"valid")
    record.write_text(row(launcher) + payload + row(metadata))
    assert _measure(folder) == before
    entry.write_text("[console_scripts]\nmy-command = provider:next\n")
    with pytest.raises(ValueError):
        _measure(folder)
    for bad_metadata in (
        "[console_scripts]\nother = provider:main\n",
        "[console_scripts]\nmy-command =\n",
        "[console_scripts]\nmy-command = invalid target\n",
        "[console_scripts]\nMy-Command = provider:main\n",
        "bad",
        "[other]\n",
        "[console_scripts]\nmy-command=x\nmy-command=y\n",
    ):
        entry.write_text(bad_metadata)
        record.write_text(row(launcher) + payload + row(metadata))
        with pytest.raises(ValueError):
            _measure(folder)
