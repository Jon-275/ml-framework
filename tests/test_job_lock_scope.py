"""The model job lock is scoped to the workspace, with an opt-in host-wide cap (ARC-13).

Every job's state (snapshots, DuckDB, SQLite control, artifacts, GTM journal)
lives under its workspace, so jobs in two unrelated workspaces may run at once.
Jobs on one workspace still serialise, and a nested job lock on the same
workspace is reentrant. ``ML_JOB_LOCK_DIR`` names a shared directory whose
lock every job also takes: a host-wide cap of one job at a time.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from ml_adapters.control import model_job_lock

HOLD = (
    "import sys\n"
    "from pathlib import Path\n"
    "from ml_adapters.control import model_job_lock\n"
    "with model_job_lock(Path(sys.argv[1])):\n"
    "    print('held', flush=True)\n"
    "    sys.stdin.read()\n"
)
TAKE = (
    "import sys\n"
    "from pathlib import Path\n"
    "from ml_adapters.control import model_job_lock\n"
    "with model_job_lock(Path(sys.argv[1])):\n"
    "    pass\n"
)


@pytest.fixture
def no_shared_lock_dir(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, str]]:
    """Run under the production default: no ``ML_JOB_LOCK_DIR``."""
    monkeypatch.delenv("ML_JOB_LOCK_DIR", raising=False)
    yield {k: v for k, v in os.environ.items() if k != "ML_JOB_LOCK_DIR"}


def _take_in_child(workspace: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Try the job lock for ``workspace`` from an independent process."""
    return subprocess.run(
        [sys.executable, "-c", TAKE, str(workspace)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )


def _hold_in_child(workspace: Path, env: dict[str, str]) -> subprocess.Popen[str]:
    """Start a process that holds the job lock for ``workspace`` until stdin closes."""
    holder = subprocess.Popen(
        [sys.executable, "-c", HOLD, str(workspace)],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert holder.stdout is not None
    assert holder.stdout.readline().strip() == "held"
    return holder


def test_two_workspaces_hold_their_job_locks_concurrently(
    tmp_path: Path, no_shared_lock_dir: dict[str, str]
) -> None:
    """Jobs in two unrelated workspaces do not wait for each other."""
    first, second = tmp_path / "first", tmp_path / "second"
    holder = _hold_in_child(first, no_shared_lock_dir)
    try:
        result = _take_in_child(second, no_shared_lock_dir)
        assert result.returncode == 0, result.stderr
        # Both in this process too: different workspaces are different locks.
        with model_job_lock(second), model_job_lock(tmp_path / "third"):
            pass
    finally:
        holder.communicate("", timeout=30)
    assert holder.returncode == 0


def test_the_same_workspace_still_serialises(
    tmp_path: Path, no_shared_lock_dir: dict[str, str]
) -> None:
    """A second job on the same workspace is refused while the first holds it."""
    workspace = tmp_path / "ws"
    with model_job_lock(workspace):
        result = _take_in_child(workspace, no_shared_lock_dir)
        # The same directory spelled differently is the same workspace.
        spelled = _take_in_child(tmp_path / "ws" / ".." / "ws", no_shared_lock_dir)
    assert result.returncode != 0
    assert "another job owns the job lock of workspace" in result.stderr
    assert str(workspace.resolve()) in result.stderr
    assert spelled.returncode != 0
    # Released on exit.
    assert _take_in_child(workspace, no_shared_lock_dir).returncode == 0


def test_the_job_lock_lives_in_the_workspace(
    tmp_path: Path, no_shared_lock_dir: dict[str, str]
) -> None:
    """The default lock file is ``WORKSPACE/.job-lock/coordinator.lock``."""
    workspace = tmp_path / "ws"
    with model_job_lock(workspace):
        assert (workspace / ".job-lock" / "coordinator.lock").exists()


def test_job_lock_is_reentrant_for_its_own_workspace_only(
    tmp_path: Path, no_shared_lock_dir: dict[str, str]
) -> None:
    """Nested locks on the held workspace are reentrant and keep the outer hold."""
    workspace = tmp_path / "ws"
    with model_job_lock(workspace):
        with model_job_lock(workspace):
            with model_job_lock(workspace.parent / "ws"):
                pass
        # The outer hold survives the nested exits.
        assert _take_in_child(workspace, no_shared_lock_dir).returncode != 0
    assert _take_in_child(workspace, no_shared_lock_dir).returncode == 0


def test_another_thread_is_not_inside_the_job(
    tmp_path: Path, no_shared_lock_dir: dict[str, str]
) -> None:
    """Reentrancy is per job context: another thread is a different job."""
    import threading

    workspace = tmp_path / "ws"
    errors: list[BaseException] = []

    def take() -> None:
        """Try the held workspace lock from this thread."""
        try:
            with model_job_lock(workspace):
                pass
        except RuntimeError as error:
            errors.append(error)

    with model_job_lock(workspace):
        thread = threading.Thread(target=take)
        thread.start()
        thread.join(timeout=30)
    assert len(errors) == 1 and "another job owns" in str(errors[0])


def test_shared_lock_dir_serialises_every_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``ML_JOB_LOCK_DIR`` caps the host at one job across all workspaces."""
    shared = tmp_path / "locks"
    monkeypatch.setenv("ML_JOB_LOCK_DIR", str(shared))
    env = os.environ.copy()
    with model_job_lock(tmp_path / "first"):
        result = _take_in_child(tmp_path / "second", env)
        # Nested jobs on another workspace stay inside the host-wide hold.
        with model_job_lock(tmp_path / "second"):
            pass
    assert result.returncode != 0
    assert "host-wide ML job cap" in result.stderr and "ML_JOB_LOCK_DIR" in result.stderr
    assert str(shared / "coordinator.lock") in result.stderr
    assert _take_in_child(tmp_path / "second", env).returncode == 0


def test_shared_lock_dir_does_not_bypass_the_workspace_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two runners with different ``ML_JOB_LOCK_DIR`` still serialise on one workspace."""
    workspace = tmp_path / "ws"
    monkeypatch.setenv("ML_JOB_LOCK_DIR", str(tmp_path / "locks-a"))
    env = {**os.environ, "ML_JOB_LOCK_DIR": str(tmp_path / "locks-b")}
    with model_job_lock(workspace):
        result = _take_in_child(workspace, env)
    assert result.returncode != 0
    assert "another job owns the job lock of workspace" in result.stderr


def test_relative_shared_lock_dir_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A relative ``ML_JOB_LOCK_DIR`` is refused before any lock is taken."""
    monkeypatch.setenv("ML_JOB_LOCK_DIR", "relative")
    with pytest.raises(ValueError, match="absolute shared lock"):
        with model_job_lock(tmp_path):
            pytest.fail("relative shared lock admitted")
