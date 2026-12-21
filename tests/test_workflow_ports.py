"""Draft file access is explicit, scoped and recoverable."""

import os
from pathlib import Path
from typing import Any

import pytest
from ml_contracts.workflow import DraftWriter

DRAFT = Path(__file__).parent / "fixtures/workflow/renewal.json"


def test_denied(tmp_path: Path) -> None:
    """Only the granted alias, scope, size and original directory are accessible."""
    from ml_delivery.model_io import draft_ports

    target = tmp_path / "input"
    target.mkdir()
    src = target / "file.csv"
    src.write_bytes(b"x")
    port = draft_ports(target, data="file.csv", data_limit=1)
    assert port.read(src.name, "data") == b"x"
    with pytest.raises(ValueError):
        port.read(src.name, "config")
    for alias in ("other.csv", "../file.csv", str(src), "-s.csv"):
        with pytest.raises(ValueError):
            port.read(alias, "data")
    src.write_bytes(b"xx")
    with pytest.raises(ValueError):
        port.read(src.name, "data")
    src.unlink()
    src.symlink_to(DRAFT)
    with pytest.raises(ValueError):
        port.read(src.name, "data")
    src.unlink()
    os.mkfifo(src)
    with pytest.raises(ValueError):
        port.read(src.name, "data")
    src.unlink()
    target.rename(tmp_path / "original")
    target.mkdir()
    src.write_bytes(b"x")
    with pytest.raises(ValueError):
        port.read(src.name, "data")
    (tmp_path / "linked").symlink_to(target)
    with pytest.raises(ValueError):
        draft_ports(tmp_path / "linked", data="file.csv", data_limit=1)


def test_create(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail before publication, recover and replay. Never overwrite an unrelated target."""
    from ml_delivery import model_io
    from ml_delivery.workflow_spec import resolve

    port: DraftWriter = model_io.draft_ports(tmp_path, output="file.yaml")
    contents = resolve(DRAFT.read_bytes(), kind="json").canonical
    dst = tmp_path / "file.yaml"
    link = os.link

    def interrupt(*args: Any, **kwargs: Any) -> None:
        """Simulate loss immediately before making the named draft visible."""
        if args[1] == "file.yaml":
            raise OSError
        link(*args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(os, "link", interrupt)
        with pytest.raises(ValueError):
            port.create(dst.name, contents, "r1")
    assert not dst.exists()
    saved = port.create(dst.name, contents, "r1")
    assert dst.read_bytes() == contents
    assert dst.stat().st_mode & 0o077 == 0
    assert model_io.draft_ports(tmp_path, output=dst.name).create(dst.name, contents, "r1") == saved
    for alias, request in (("other.yaml", "r1"), (dst.name, "r2")):
        with pytest.raises(ValueError):
            model_io.draft_ports(tmp_path, output=alias).create(alias, contents, request)
    dst.write_bytes(b"edited")
    with pytest.raises(ValueError):
        port.create(dst.name, contents, "r1")
    assert dst.read_bytes() == b"edited"


def test_unowned(tmp_path: Path) -> None:
    """Byte equality alone cannot prove an existing file belongs to a request."""
    from ml_delivery.model_io import draft_ports
    from ml_delivery.workflow_spec import resolve

    content = resolve(DRAFT.read_bytes()).canonical
    dst = tmp_path / "model.yaml"
    dst.write_bytes(content)
    with pytest.raises(ValueError):
        draft_ports(tmp_path, output=dst.name).create(dst.name, content, "r1")
    assert list(tmp_path.iterdir()) == [dst]


@pytest.mark.parametrize("failed_sync", [1, 2, 3, 4, 5])
def test_retry_before_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_sync: int
) -> None:
    """Interrupt each durable boundary. Retry cannot get stuck on an unpublished stage."""
    from ml_delivery.model_io import draft_ports
    from ml_delivery.workflow_spec import resolve

    output = "model.yaml"
    writer = draft_ports(tmp_path, output=output)
    content = resolve(DRAFT.read_bytes()).canonical
    sync = os.fsync
    count = 0

    def fail(fd: int) -> None:
        """Simulate an interrupted flush without touching unrelated files."""
        nonlocal count
        count += 1
        if count == failed_sync:
            raise OSError
        sync(fd)

    with monkeypatch.context() as ctx:
        ctx.setattr(os, "fsync", fail)
        with pytest.raises(ValueError):
            writer.create(output, content, "request")
    result = writer.create(output, content, "request")
    assert (tmp_path / output).read_bytes() == content
    assert result == writer.create(output, content, "request")


def test_lock_busy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A paused writer must not block the entire project indefinitely."""
    import fcntl

    from ml_delivery.model_io import draft_ports
    from ml_delivery.workflow_spec import resolve

    def busy(fd: int, flags: int) -> None:
        """Fail quickly if the service forgot the nonblocking flag."""
        assert flags & fcntl.LOCK_NB
        raise BlockingIOError

    monkeypatch.setattr(fcntl, "flock", busy)
    writer = draft_ports(tmp_path, output="a.yaml")
    with pytest.raises(ValueError):
        writer.create("a.yaml", resolve(DRAFT.read_bytes()).canonical, "req")
    assert not list(tmp_path.iterdir())
