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

class Guard:
    def find_spec(self, fullname, *args):
        guard('import', (fullname,))
sys.meta_path.insert(0, Guard())
sys.addaudithook(guard)
"""


def test_arch(tmp_path: Path) -> None:
    """Execute supplied predictions with a tripwire, checking that the tripwire works."""
    for expression, denied in [
        ("import sklearn", True),
        ("import importlib; importlib.import_module('ml_delivery')", True),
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


def test_owner_and_gate_map() -> None:
    """Assert ownership per record, with a named minimum gate for each extension point."""
    table = (
        (ROOT / "engineering/README.md").read_text().split("## Choose the evidence boundary")[-1]
    )
    for entry, owner in {
        "run_experiment": "ml_delivery/src/ml_delivery/runner",
        "compare": "ml_framework/src/ml_framework/assessment",
        "export_scores": "ml_delivery/src/ml_delivery/intake",
        "audit_brief": "ml_delivery/src/ml_delivery/brief",
    }.items():
        (row,) = [row for row in table.splitlines() if f"`{entry}`" in row]
        assert f"(../packages/{owner}.py)" in row
    rows = [row.split(" | ") for row in table.splitlines() if row.startswith("| ")]
    ids = [f"C{i:02}" for i in range(1, 13)] + [f"S{i:02}" for i in range(1, 10)]
    for key in ids + [
        "fit_and_evaluate",
        "score",
        "monitor",
        "compare",
        "BaseRun",
        "Model",
        "ModelIO",
        "ModelReport",
    ]:
        (record,) = [row for row in rows if row[0] == f"| {key}"]
        assert len(record) == 3 and len(record[-1]) >= 20
