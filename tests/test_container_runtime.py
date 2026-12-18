"""Runtime configuration and ownership behavior independent of Docker availability."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from ml_adapters.container_runtime import ContainerConfig, DockerRuntime
from ml_adapters.control import model_job_lock
from pydantic import ValidationError


@pytest.mark.parametrize(
    "update",
    [
        {"data_volume": "same", "lock_volume": "same"},
        {"data_volume": "bad,name"},
        {"image": "--privileged"},
        {"image": "image name"},
        {"cpus": 0},
        {"memory_mb": 512},
    ],
)
def test_reject_invalid_runtime_configuration(update: dict[str, object]) -> None:
    """Shared volumes, unsafe names or images and too few resources are refused."""
    with pytest.raises(ValidationError):
        ContainerConfig.model_validate(update)


def test_container_arguments_preserve_paths_and_cli_values(tmp_path: Path) -> None:
    """Container arguments preserve paths and cli values."""
    folder = tmp_path / "data with spaces"
    folder.mkdir()
    runtime = DockerRuntime(ContainerConfig(context="rancher-desktop", input_directory=folder))
    command = runtime.command(["demo", "--run-id", "literal;echo"])
    assert command[-3:] == ["demo", "--run-id", "literal;echo"]
    assert f"type=bind,source={folder},target=/inputs,readonly" in command
    assert "--read-only" in command and "--cap-drop=ALL" in command
    assert command[command.index("--network") + 1] == "none"
    assert command[:3] == ["docker", "--context", "rancher-desktop"]


def test_unavailable_runtime_is_reported() -> None:
    """Unavailable runtime is reported."""
    assert not DockerRuntime(ContainerConfig(), binary="nonexistent-ml-runtime").available()


def test_shared_lock_directory_coordinates_processes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shared lock directory coordinates processes."""
    monkeypatch.setenv("ML_JOB_LOCK_DIR", str(tmp_path / "locks"))
    code = (
        "from pathlib import Path; from ml_adapters.control import model_job_lock; "
        f"lock=model_job_lock(Path({str(tmp_path / 'other')!r})); lock.__enter__()"
    )
    with model_job_lock(tmp_path / "workspace"):
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=os.environ.copy(),
            timeout=10,
        )
        assert result.returncode != 0 and "another job owns" in result.stderr
    assert (
        subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=10).returncode
        == 0
    )


def test_relative_lock_directory_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Relative lock directory rejected."""
    monkeypatch.setenv("ML_JOB_LOCK_DIR", "relative")
    with pytest.raises(ValueError, match="absolute shared lock"):
        with model_job_lock(Path("/unused-workspace")):
            pytest.fail("relative shared lock admitted")
