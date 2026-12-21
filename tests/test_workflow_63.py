"""Run the installed guide contract against the active development interpreter."""

import sys
from copy import deepcopy
from pathlib import Path

import pytest


def test_parity(tmp_path: Path) -> None:
    """Require the same committed evidence in Python, separate CLI processes and kernels."""
    from scripts.check_guides import compare_guides, workflow_guides

    evidence = workflow_guides(tmp_path, Path(sys.executable).parent)
    assert evidence["counts"] == {"train": 900, "validation": 300, "audit": 300, "purged": 0}
    assert evidence["shifts"].keys() == {"input", "score"}
    compare_guides(evidence, evidence)
    changed = deepcopy(evidence)
    changed["reports"]["renewal01"]["metrics"][0]["uncertainty"]["lower"] = 0.03
    with pytest.raises(ValueError, match="parity"):
        compare_guides(evidence, changed)
    changed = deepcopy(evidence)
    changed["reports"]["renewal01"]["markdown"] += "Additional claim"
    with pytest.raises(ValueError, match="parity"):
        compare_guides(evidence, changed)
    for key in ("membership", "predictions", "decision", "shifts"):
        changed = dict(evidence)
        changed[key] = None
        with pytest.raises(ValueError):
            compare_guides(evidence, changed)


def test_missing_figure_comparison() -> None:
    """Identical decisions and score digests alone cannot certify report parity."""
    from scripts.check_guides import compare_guides

    partial = dict(
        membership="same",
        predictions="same",
        decision={},
        counts={},
        shifts={},
        monitor={},
        config="same",
    )
    with pytest.raises(ValueError):
        compare_guides(partial, partial)
