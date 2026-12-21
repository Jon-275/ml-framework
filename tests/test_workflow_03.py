"""Verify that supplied-pair analysis needs no training, workspace or release services."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_NO_TRAINING = """
import sys

def guard(event, args):
    if event == 'import' and args[0].partition('.')[0] in {
        'ml_delivery', 'ml_adapters', 'ml_http', 'sklearn', 'pandas', 'duckdb', 'pyarrow'
    }:
        raise ImportError("unexpected operational or training import: " + args[0])

sys.addaudithook(guard)
"""


def test_arch(tmp_path: Path) -> None:
    """Execute supplied predictions with a tripwire, checking that the tripwire works."""
    for expression, denied in [
        ("import sklearn", True),
        ("import ml_delivery.runner", True),
        (
            """from ml_framework.assessment import example, compare
from ml_framework.evidence import describe_assessment
p, panel = example()
result = compare(p, panel)
assert result.gain == 0.2275
assert describe_assessment(p, result).sampling == "entity"
""",
            False,
        ),
    ]:
        check = subprocess.run(
            [sys.executable, "-BI", "-c", _NO_TRAINING + expression],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        if denied:
            assert check.returncode != 0 and "unexpected operational" in check.stderr
        else:
            assert check.returncode == 0, check.stderr
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["run_experiment", "compare", "audit_brief", "export_scores"])
def test_engineering_map_names_real_entry_points(name: str) -> None:
    """Keep the cross-package trace discoverable in the engineering guide."""
    table = (
        (ROOT / "engineering/README.md").read_text().partition("## Choose the evidence boundary")[2]
    )
    assert table.count(f"`{name}`") == 1
