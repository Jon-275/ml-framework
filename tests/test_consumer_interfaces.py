"""Characterize imports and commands used outside the framework before moving code."""

import csv
import json
from importlib import import_module
from pathlib import Path

import pytest
from ml_contracts.cli import main as contracts
from ml_delivery.cli import build_parser
from ml_delivery.cli import main as delivery

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/consumer-imports.csv"


def test_consumer_imports() -> None:
    with FIXTURE.open(encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == len({row["module"] for row in rows}) == 43
    assert sum(len(row["names"].split()) for row in rows) == 171
    for row in rows:
        module = import_module(row["module"])
        for name in row["names"].split():
            # Python's from-import also resolves submodules outside __all__.
            if not hasattr(module, name):
                import_module(f"{module.__name__}.{name}")
            assert hasattr(module, name), (module.__name__, name)


def test_delivery_commands_are_discoverable(capsys: pytest.CaptureFixture[str]) -> None:
    commands = """
    report init inspect-data freeze-data profile-data plan export-scores freeze-plan
    evaluate inspect recover-assessment prepare-demo demo run status forecast-demo forecast-run
    prepare-electricity
    prepare-public public-demo cluster-demo tabular-run activate active-model freeze-reference
    rollback schedule-add schedule-pause schedule-resume schedule-run schedule-start
    schedule-status schedule-stop schedule-tick score-active
    """
    from argparse import _SubParsersAction

    parser = build_parser()
    (subcommands,) = [a for a in parser._actions if isinstance(a, _SubParsersAction)]
    assert set(commands.split()) == set(subcommands.choices)
    for command in commands.split():
        with pytest.raises(SystemExit) as exit_info:
            parser.parse_args(["--workspace", "unused", command, "--help"])
        assert exit_info.value.code == 0
        assert command in capsys.readouterr().out


def test_consumer_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    model = ROOT / "models/synthetic-renewal/logistic-regression.json"
    assert contracts(["validate", "model", str(model)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["valid"] and result["activation_verified"] is False
    assert result["kind"] == "model" and len(result["digest"]) == 64
    assert contracts(["schema", "forecast"]) == 0
    schema = ROOT / "packages/ml_contracts/src/ml_contracts/schemas/forecast-0.1.0.json"
    assert json.loads(capsys.readouterr().out) == json.loads(schema.read_text())
    assert delivery(["--workspace", str(tmp_path), "schedule-status"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["daemon_enabled"] is False and status["enabled"] is False
    assert status["schedules"] == status["occurrences"] == status["attempts"] == []
    assert status["notices"]["pending"] == 0


def test_projected_batch_example(tmp_path: Path) -> None:
    """A fresh caller can fix a refused request and recover its exact score receipt."""
    from examples.score_batch import demonstrate

    example = demonstrate(tmp_path)
    assert example["rows"] == 8
    assert example["refused"] is True
    assert len(str(example["digest"])) == 64
