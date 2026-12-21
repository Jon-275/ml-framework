"""Check the compatibility inventory without constructing or fitting any estimator."""

import json
import tomllib
from collections.abc import Iterator
from pathlib import Path

import pytest
from ml_contracts import AlgorithmSpec
from ml_framework import algorithm_catalog as catalog
from ml_framework.algorithms import check_implementation_version
from ml_framework.forecast_models import UnknownForecasterError, forecaster_id
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "engineering/roadmap/estimators.md"
TASKS = {"classification", "regression", "clustering", "forecasting"}


def test_every_builtin_spelling_preserves_its_task_and_estimator() -> None:
    """Bind the published mapping to both accepted and refused lookups."""
    assert "](estimators.md)" in GUIDE.with_name("README.md").read_text()
    package = ROOT / "packages/ml_framework/pyproject.toml"
    extras = tomllib.loads(package.read_text())["project"]["optional-dependencies"]
    pairs: set[tuple[str, str]] = set()
    names: dict[str, dict[str, str]] = {}
    defaults: dict[str, str] = {}
    for line in GUIDE.read_text().splitlines():
        if not line.startswith("| `"):
            continue
        cells = [cell.strip().replace("`", "") for cell in line.strip("|").split("|")]
        identifier, task, aliases, implementation, providers, extra = cells
        assert task in TASKS and (identifier, task) not in pairs
        pairs.add((identifier, task))
        entry = catalog.get(identifier)
        _, catalog_task = catalog.resolve(identifier, task)
        assert entry.estimators[catalog_task] == implementation
        assert ", ".join(entry.distributions) == providers
        if extra == "base":
            assert providers == "ml-framework"
        else:
            assert extra == ("forecast" if task == "forecasting" else "tabular")
            available = {Requirement(raw).name for raw in extras[extra]}
            assert set(entry.distributions) <= available
        for name in [identifier, *aliases.split(", ")]:
            defaults.setdefault(name, task)
            assert task not in names.setdefault(name, {})
            names[name][task] = identifier
    assert len(pairs) == 20
    assert pairs == {(a.id, task) for a in catalog.ALGORITHMS for task in a.tasks}
    assert len(catalog.ALGORITHMS) == 16
    assert len(names) == 16 + 25
    assert set(names) == {name for a in catalog.ALGORITHMS for name in (a.id, *a.aliases)}
    for name, mapping in names.items():
        assert catalog.resolve(name)[1] == defaults[name]
        for task in TASKS:
            if task in mapping:
                entry, resolved = catalog.resolve(name, task)
                assert (entry.id, resolved) == (mapping[task], task)
                assert catalog.canonical_id(name, task) == mapping[task]
            else:
                with pytest.raises(ValueError, match="unknown"):
                    catalog.resolve(name, task)
                assert catalog.canonical_id(name, task) is None
        if "forecasting" in mapping and mapping["forecasting"] != "prophet":
            assert forecaster_id(name) == mapping["forecasting"]
        else:
            with pytest.raises(UnknownForecasterError):
                forecaster_id(name)


def specifications(value: object) -> Iterator[AlgorithmSpec]:
    """Visit nested schedules and receipts as well as standalone model files."""
    if isinstance(value, dict):
        if "algorithm_id" in value:
            yield AlgorithmSpec.model_validate_json(json.dumps(value))
        for child in value.values():
            yield from specifications(child)
    elif isinstance(value, list):
        for child in value:
            yield from specifications(child)


def test_checked_in_algorithm_contracts_resolve_without_rewriting() -> None:
    """Keep historical names intact and account for every version mismatch."""
    resolved: dict[str, tuple[str, str]] = {}
    incompatible: dict[str, str] = {}
    for folder in ("models", "examples/contracts", "tests/fixtures"):
        for path in (ROOT / folder).rglob("*.json"):
            raw = path.read_bytes()
            for spec in specifications(json.loads(raw)):
                key = path.relative_to(ROOT).as_posix()
                assert key not in resolved
                digest = spec.digest()
                entry, task = catalog.resolve(spec.algorithm_id, spec.task)
                assert task == spec.task
                resolved[key] = (spec.algorithm_id, entry.id)
                if spec.implementation_version != catalog.library_version(entry.id):
                    with pytest.raises(ValueError, match="does not match"):
                        check_implementation_version(spec, entry.id)
                    incompatible[key] = spec.implementation_version
                else:
                    check_implementation_version(spec, entry.id)
                assert spec.digest() == digest
            assert path.read_bytes() == raw
    logistic = ("sklearn.logistic-regression", "logistic-regression")
    forest = ("sklearn.random-forest", "random-forest")
    pooled = ("mlforecast-random-forest", "mlforecast-random-forest")
    ets = ("autoets", "autoets")
    assert resolved == {
        "examples/contracts/electricity-model.json": ets,
        "examples/contracts/forecast-schedule.json": ("seasonal-naive", "seasonal-naive"),
        "tests/fixtures/legacy-release.json": logistic,
        "models/bank/logistic-regression.json": logistic,
        "models/bank/random-forest.json": forest,
        "models/synthetic-renewal/logistic-regression.json": logistic,
        "models/synthetic-renewal/random-forest.json": forest,
        "models/bike/random-forest-regressor.json": (
            "sklearn.random-forest-regressor",
            "random-forest",
        ),
        "models/bike/ridge.json": ("sklearn.ridge", "ridge"),
        "models/profiles/kmeans.json": ("sklearn.kmeans", "kmeans"),
        "models/profiles/minibatch-kmeans.json": ("sklearn.minibatch-kmeans", "minibatch-kmeans"),
        "models/electricity/autoets-24h.json": ets,
        "models/electricity/autoets-168h.json": ets,
        "models/electricity/mlforecast-random-forest-24h.json": pooled,
        "models/electricity/mlforecast-random-forest-168h.json": pooled,
    }
    assert incompatible == {
        "examples/contracts/electricity-model.json": "unresolved",
        "examples/contracts/forecast-schedule.json": "0.1.0",
    }
