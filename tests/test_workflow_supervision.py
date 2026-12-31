"""Exercise group cleanup with a real helper that ignores the first stop signal."""

import socket
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from ml_adapters import workflow_ledger as ledger
from ml_delivery import workflow_jobs as jobs
from tests.test_workflow_2a import SEALED


def test_helper_stops_on_memory_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The group leader exits on TERM, but the helper keeps a socket until killed."""
    now = datetime.now(UTC)
    claim = ledger.RequestReceipt(
        binding=SEALED,
        job_id="job",
        attempt_id="attempt",
        state="running",
        created_at=now,
        updated_at=now,
        lease_until=now + timedelta(seconds=30),
    )
    helper = """
import signal, socket, sys
signal.signal(signal.SIGTERM, signal.SIG_IGN)
with socket.socket(fileno=int(sys.argv[1])) as link:
    link.settimeout(15)
    link.sendall(b"!")
    link.recv(1)
"""
    leader = f"""
import subprocess, sys
subprocess.run([sys.executable, "-I", "-c", {helper!r}, sys.argv[1]], pass_fds=(int(sys.argv[1]),))
"""
    launch = subprocess.Popen
    monitor, child = socket.socketpair()
    with monitor, child:
        monitor.settimeout(5)

        def spawn(args: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
            """Replace the estimator command while preserving supervisor isolation."""
            assert kwargs["start_new_session"]
            fd = child.fileno()
            proc = launch([sys.executable, "-I", "-c", leader, str(fd)], pass_fds=(fd,), **kwargs)
            child.close()
            return proc

        def usage(pid: int) -> int:
            """Breach the budget only after the helper has installed its signal handler."""
            assert monitor.recv(1) == b"!"
            return 2 * 1024**2

        monkeypatch.setattr(subprocess, "Popen", spawn)
        monkeypatch.setattr(jobs, "_budget", Mock(return_value=Mock(memory_mib=1)))
        monkeypatch.setattr(jobs, "current", Mock(return_value=claim))
        monkeypatch.setattr(jobs, "_memory", usage)
        with pytest.raises(MemoryError):
            jobs.supervise(tmp_path, claim)
        assert monitor.recv(1) == b""


def test_reaped_leader_never_receives_group_signals(monkeypatch: pytest.MonkeyPatch) -> None:
    """A completed child no longer reserves its process group ID."""
    import os

    send = Mock()
    monkeypatch.setattr(os, "killpg", send)
    jobs._stop_group(Mock(returncode=1))
    send.assert_not_called()
