"""Artifact storage must fail before writing on unsupported systems."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from ml_adapters import artifacts
from ml_adapters.artifacts import ArtifactStore


@pytest.mark.parametrize("flag", ["O_NOFOLLOW", "O_NONBLOCK", "link", "non-posix"])
def test_required_file_flags(tmp_path: Path, flag: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never fall back to following links or create a store that cannot read its files."""
    destination = tmp_path / "unsupported"
    with monkeypatch.context() as environment:
        capabilities = SimpleNamespace(**vars(os))
        if flag == "non-posix":
            capabilities.name = "nt"
        else:
            delattr(capabilities, flag)
        environment.setattr(artifacts, "os", capabilities)
        with pytest.raises(RuntimeError, match="POSIX"):
            ArtifactStore(destination)
        assert not destination.exists()
    store = ArtifactStore(destination)
    digest = store.save_object({"example": 1})
    assert store.save_object({"example": 1}) == digest
    assert store.verify(digest)
