"""Run the installed guide contract against the active development interpreter."""

import sys
from pathlib import Path

import pytest


def test_parity(tmp_path: Path) -> None:
    """Require the same committed evidence in Python, separate CLI processes and kernels."""
    from scripts.check_guides import compare_guides, workflow_guides

    evidence = workflow_guides(tmp_path, Path(sys.executable).parent)
    assert evidence["counts"] == {"train": 900, "validation": 300, "audit": 300, "purged": 0}
    assert evidence["shifts"].keys() == {"input", "score"}
    compare_guides(evidence, evidence)
    for key in ("membership", "predictions", "decision", "shifts"):
        changed = dict(evidence)
        changed[key] = None
        with pytest.raises(ValueError):
            compare_guides(evidence, changed)
