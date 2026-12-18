"""Tests must never share a model job lock with other test processes.

``model_job_lock`` takes a lock in the job's workspace and, when
``ML_JOB_LOCK_DIR`` is set, a host-wide cap lock in that directory. Before
ARC-13 the default was one lock per user and host
(``$TMPDIR/ml-platform-user-<uid>/coordinator.lock``), and tests that ran
under it contended with every other test process on the machine (a second
checkout, another pytest run, the doc-example runner) and failed with "another
job owns this workspace". The root ``conftest.py`` still gives each test its
own ``ML_JOB_LOCK_DIR`` so that no test can share a cap with anything outside
it; these tests pin that, and that the old host path is no longer used.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from ml_adapters.control import model_job_lock

OLD_HOST_DEFAULT = Path(tempfile.gettempdir()) / f"ml-platform-user-{os.getuid()}"


def _lock_dir() -> Path:
    return Path(os.environ["ML_JOB_LOCK_DIR"])


def test_each_test_gets_a_private_absolute_lock_directory(
    isolated_job_lock_dir: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """The root conftest gives each test a fresh absolute cap directory."""
    lock_dir = _lock_dir()
    assert lock_dir == isolated_job_lock_dir
    assert lock_dir.is_absolute()
    assert lock_dir.resolve() != OLD_HOST_DEFAULT.resolve()
    # A fresh numbered directory under this session's base temp: unique per test.
    assert lock_dir.parent == tmp_path_factory.getbasetemp()
    assert lock_dir.name.startswith("job-locks")


def test_job_lock_is_created_in_the_private_directory_and_released(tmp_path: Path) -> None:
    """Both lock files are created where expected and released on exit."""
    with model_job_lock(tmp_path):
        assert (_lock_dir() / "coordinator.lock").exists()
        assert (tmp_path / ".job-lock" / "coordinator.lock").exists()
    # Released on exit: an independent process can take it immediately.
    script = (
        "import sys\nfrom pathlib import Path\n"
        "from ml_adapters.control import model_job_lock\n"
        "with model_job_lock(Path(sys.argv[1])):\n    pass\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_job_runs_while_another_process_holds_the_old_host_default_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A holder of the pre-ARC-13 host lock file does not block a job.

    Both this process and the holder see a private temp root standing in for
    the host's, so the real host lock is never touched.
    """
    fake_tmp = tmp_path / "host-tmp"
    old_lock = fake_tmp / f"ml-platform-user-{os.getuid()}"
    old_lock.mkdir(parents=True)
    monkeypatch.setattr(tempfile, "tempdir", str(fake_tmp))
    monkeypatch.delenv("ML_JOB_LOCK_DIR")
    env = {k: v for k, v in os.environ.items() if k != "ML_JOB_LOCK_DIR"}
    env["TMPDIR"] = str(fake_tmp)
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "from pathlib import Path\n"
            "from ml_adapters.control import coordinator_lock\n"
            "with coordinator_lock(Path(sys.argv[1])):\n"
            "    print('held', flush=True)\n"
            "    sys.stdin.read()\n",
            str(old_lock),
        ],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "held"
        with model_job_lock(tmp_path / "workspace"):
            pass
    finally:
        holder.communicate("", timeout=30)
    assert holder.returncode == 0
