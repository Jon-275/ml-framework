"""A lost export cannot reopen the sealed observations."""

import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest
from ml_contracts import canonical_digest
from ml_contracts.sqlite import connect_sqlite
from ml_delivery import assessment

# Pinned example digest from the installed-package probe, independent of the worker.
EXAMPLE_RESULT = "eca989ae037fd44be17a0d73303b9ceb09d41d6003d2e1fe3ddbd644ec35e482"


def _exit_before_export(path: Path, data: str) -> None:
    """Stop the disposable worker at the first report write, without unwinding."""
    assert path.parent.name == "results" and path.name == EXAMPLE_RESULT
    os._exit(73)


def test_lost_export_consumes_the_whole_panel(tmp_path: Path) -> None:
    """Keep the plan ID outside the failed worker and check the durable seal twice."""
    plan, panel = assessment.example()
    plan_id = assessment.freeze(tmp_path, plan)
    worker = subprocess.run(
        [sys.executable, __file__, str(tmp_path), plan_id], timeout=30, check=False
    )
    assert worker.returncode == 73

    expected = {
        (
            canonical_digest([entity, cutoff.isoformat(), outcome.isoformat()]),
            plan_id,
            EXAMPLE_RESULT,
        )
        for entity, cutoff, outcome in (member.observation() for member in plan.population)
    }
    assert len(expected) == len(panel) == 12
    root = tmp_path / "assessments"

    def check_seal() -> None:
        """Read committed rows through a new connection, without asking for the result."""
        with closing(connect_sqlite(root / "audit.sqlite", read_only=True)) as db:
            claims = db.execute("SELECT member, plan, result FROM claims").fetchall()
        assert len(claims) == 12
        assert set(claims) == expected
        exports = root / "results"
        assert not exports.exists() or not list(exports.iterdir())

    check_seal()
    with patch.object(assessment, "compare", side_effect=AssertionError("reused panel")):
        with pytest.raises(ValueError, match="consumed"):
            assessment.evaluate(tmp_path, plan_id, panel)
    check_seal()


if __name__ == "__main__":
    with patch.object(assessment, "_save", _exit_before_export):
        assessment.evaluate(Path(sys.argv[1]), sys.argv[2], assessment.example()[1])
