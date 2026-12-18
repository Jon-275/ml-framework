"""Runs of a ``factory=`` plug-in are never reused, and never promoted from an earlier run.

A registered factory is arbitrary code: its fingerprint
(:func:`ml_framework.algorithm_catalog.factory_fingerprint`) covers what static
analysis can see, but not behaviour that changes without a code or setting
change (a file or environment variable it reads). So a run whose model a
``factory=`` plug-in builds is recorded ``not_reusable: factory_plugin``: the
run journal retrains it on every attempt, whatever its ``runtime_digest``, and
promotion accepts its evidence only from the process that just produced it.
``estimator=`` plug-ins, which the catalog builds, keep digest-based reuse.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from ml_adapters import SnapshotStore
from ml_adapters.control import RunJournal
from ml_contracts import ModelContract
from ml_delivery import runner
from ml_delivery.demo import demo_model, demo_policy
from ml_delivery.releases import freeze_reference, promote_run
from ml_delivery.runner import run_experiment
from ml_framework import algorithm_catalog as catalog
from ml_framework.preprocessing import make_preprocessor

FACTORY_PLUGIN = "factory-trees"
ESTIMATOR_PLUGIN = "estimator-trees"


def make_factory_model(spec: Any, dataset: Any) -> Any:
    """An old-style factory: the dataset's preprocessor, then extra trees."""
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.pipeline import Pipeline

    return Pipeline(
        [
            ("features", make_preprocessor(dataset)),
            ("estimator", ExtraTreesClassifier(n_estimators=20, random_state=0)),
        ]
    )


@pytest.fixture
def plugins() -> Iterator[None]:
    """A ``factory=`` and an ``estimator=`` plug-in, registered for one test."""
    from ml_framework.model_registry import AlgorithmRegistration, register_algorithm

    with pytest.deprecated_call():
        register_algorithm(
            AlgorithmRegistration(
                algorithm_id=FACTORY_PLUGIN, task="classification", factory=make_factory_model
            )
        )
    register_algorithm(
        AlgorithmRegistration(
            algorithm_id=ESTIMATOR_PLUGIN,
            task="classification",
            estimator="sklearn.ensemble:ExtraTreesClassifier",
            defaults={"n_estimators": 20, "random_state": 0, "n_jobs": 1},
        )
    )
    try:
        yield
    finally:
        for algorithm_id in (FACTORY_PLUGIN, ESTIMATOR_PLUGIN):
            catalog.unregister(algorithm_id)


@pytest.fixture
def large_workspace(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """The demo's default-size snapshot: enough evidence for a significant activation."""
    from ml_delivery.demo import prepare_demo

    return tmp_path, prepare_demo(tmp_path, rows=1500, seed=7)


def _contract(root: Path, snapshot: str, algorithm_id: str) -> ModelContract:
    """The demo contract on ``snapshot`` with ``algorithm_id``, built by the catalog."""
    spec = SnapshotStore(root / "snapshots").load(snapshot)[0].spec
    draft = demo_model(spec)
    run_experiment(root, draft, demo_policy(), snapshot, "reference")
    contract = freeze_reference(root, draft, demo_policy(), "reference")
    data = contract.model_dump(mode="json")
    data["algorithm"]["algorithm_id"] = algorithm_id
    data["algorithm"]["parameters"] = {}
    return ModelContract.model_validate_json(json.dumps(data))


def test_a_factory_plugin_run_retrains_on_every_attempt(
    demo_workspace: tuple[Path, dict[str, str]], plugins: None
) -> None:
    """The journal never returns a factory plug-in's stored result; it retrains."""
    root, prepared = demo_workspace
    snapshot = prepared["csv_snapshot"]
    contract = _contract(root, snapshot, FACTORY_PLUGIN)
    first = run_experiment(root, contract, demo_policy(), snapshot, "factory-run")
    assert first.not_reusable == "factory_plugin"
    second = run_experiment(root, contract, demo_policy(), snapshot, "factory-run")
    assert second.not_reusable == "factory_plugin"
    assert RunJournal(root / "control.sqlite").status("factory-run")["attempts"] == 2


def test_an_estimator_plugin_run_is_reused_by_its_digest(
    demo_workspace: tuple[Path, dict[str, str]], plugins: None
) -> None:
    """An ``estimator=`` plug-in, built by the catalog, keeps digest-based reuse."""
    root, prepared = demo_workspace
    snapshot = prepared["csv_snapshot"]
    contract = _contract(root, snapshot, ESTIMATOR_PLUGIN)
    first = run_experiment(root, contract, demo_policy(), snapshot, "estimator-run")
    assert first.not_reusable is None
    assert run_experiment(root, contract, demo_policy(), snapshot, "estimator-run") == first
    assert RunJournal(root / "control.sqlite").status("estimator-run")["attempts"] == 1


def make_factory_regressor(spec: Any, dataset: Any) -> Any:
    """An old-style regression factory: the dataset's preprocessor, then extra trees."""
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.pipeline import Pipeline

    return Pipeline(
        [
            ("features", make_preprocessor(dataset)),
            ("estimator", ExtraTreesRegressor(n_estimators=10, random_state=0)),
        ]
    )


def test_a_tabular_factory_plugin_run_retrains_and_promotes_only_fresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression runs of a factory plug-in are rebuilt and need fresh promotion evidence."""
    import numpy as np
    import pandas as pd
    from ml_contracts import DatasetSpec
    from ml_delivery.models import public_model, public_policy
    from ml_delivery.public_data import freeze_public
    from ml_delivery.tabular_runner import run_tabular
    from ml_framework.model_registry import AlgorithmRegistration, register_algorithm

    rng = np.random.default_rng(7)
    n = 200
    frame = pd.DataFrame(
        {
            "row_id": np.arange(n),
            "observed_at": pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC"),
            "x": rng.normal(size=n),
        }
    )
    frame["target"] = 3 * frame.x + rng.normal(0, 0.1, n)
    spec = DatasetSpec.model_validate_json(
        json.dumps(
            {
                "dataset_id": "factory-regression",
                "columns": [
                    {"name": "row_id", "dtype": "integer"},
                    {"name": "observed_at", "dtype": "datetime"},
                    {"name": "x", "dtype": "float"},
                    {"name": "target", "dtype": "float", "availability": "after_outcome"},
                ],
                "features": ["x"],
                "target": "target",
                "primary_key": ["row_id"],
                "time_column": "observed_at",
                "split": {"strategy": "temporal"},
            }
        )
    )
    snapshot = freeze_public(
        tmp_path, spec, frame, {"fixture": "factory"}, frame.observed_at.max().to_pydatetime()
    )["database_snapshot"]
    ridge = public_model(spec, "ridge")
    run_tabular(tmp_path, ridge, snapshot, "reference", public_policy(ridge))
    ridge = freeze_reference(tmp_path, ridge, public_policy(ridge), "reference")
    data = ridge.model_dump(mode="json")
    data["algorithm"]["algorithm_id"] = "factory-regressor"
    data["algorithm"]["parameters"] = {}
    contract = ModelContract.model_validate_json(json.dumps(data))
    policy = public_policy(contract)
    with pytest.deprecated_call():
        register_algorithm(
            AlgorithmRegistration(
                algorithm_id="factory-regressor",
                task="regression",
                factory=make_factory_regressor,
            )
        )
    try:
        first = run_tabular(tmp_path, contract, snapshot, "tabular-factory", policy)
        assert first.not_reusable == "factory_plugin"
        run_tabular(tmp_path, contract, snapshot, "tabular-factory", policy)
        assert RunJournal(tmp_path / "control.sqlite").status("tabular-factory")["attempts"] == 2
        monkeypatch.setattr(runner, "_FRESH_FACTORY_RUNS", {})
        with pytest.raises(ValueError, match="factory_plugin"):
            promote_run(tmp_path, contract, policy, "tabular-factory")
        run_tabular(tmp_path, contract, snapshot, "tabular-factory", policy)
        assert promote_run(tmp_path, contract, policy, "tabular-factory").decision is not None
    finally:
        catalog.unregister("factory-regressor")


def test_a_promoted_factory_run_is_spent_and_its_retry_reconciles(
    large_workspace: tuple[Path, dict[str, str]], plugins: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After promotion committed, a retry (as after a scheduler crash) finishes cleanly.

    The run was used as evidence, so it is not rebuilt: the journal returns the
    promoted result and the promotion returns its stored receipt.
    """
    root, prepared = large_workspace
    snapshot = prepared["csv_snapshot"]
    contract = _contract(root, snapshot, FACTORY_PLUGIN)
    policy = demo_policy()
    first = run_experiment(root, contract, policy, snapshot, "crash-run")
    receipt = promote_run(root, contract, policy, "crash-run")
    assert receipt.activated
    monkeypatch.setattr(runner, "_FRESH_FACTORY_RUNS", {})  # the worker restarted
    again = run_experiment(root, contract, policy, snapshot, "crash-run")
    assert again == first
    assert RunJournal(root / "control.sqlite").status("crash-run")["attempts"] == 1
    assert promote_run(root, contract, policy, "crash-run") == receipt


def test_a_rejected_factory_candidate_is_spent_and_retried_under_a_new_run_id(
    demo_workspace: tuple[Path, dict[str, str]], plugins: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Any committed comparison spends a run id: its retry replays; a new run id rebuilds.

    A crash after a committed rejection, then a retry under the same run id,
    replays the stored result and receipt, so the decision always matches the
    result it was made on. A rebuild needs a new run id (the next scheduled
    occurrence has one); comparing the spent run again is refused.
    """
    root, prepared = demo_workspace
    snapshot = prepared["csv_snapshot"]
    contract = _contract(root, snapshot, FACTORY_PLUGIN)
    policy = demo_policy()
    first = run_experiment(root, contract, policy, snapshot, "challenger")
    rejected = promote_run(root, contract, policy, "challenger")
    # The demo policy needs more evidence (min_events) than this run has.
    assert not rejected.activated
    monkeypatch.setattr(runner, "_FRESH_FACTORY_RUNS", {})  # the worker restarted
    again = run_experiment(root, contract, policy, snapshot, "challenger")
    assert again == first  # replayed, not rebuilt
    assert RunJournal(root / "control.sqlite").status("challenger")["attempts"] == 1
    replayed = promote_run(root, contract, policy, "challenger")
    assert replayed == rejected
    assert replayed.candidate is not None
    assert replayed.candidate.artifact_sha256 == again.artifact_sha256
    with pytest.raises(ValueError, match="new run id"):
        promote_run(root, contract, policy, "challenger", "challenger-again")
    # A new run id rebuilds, and its fresh evidence can be compared.
    fresh = run_experiment(root, contract, policy, snapshot, "challenger-2")
    assert fresh.not_reusable == "factory_plugin"
    assert promote_run(root, contract, policy, "challenger-2").decision is not None


def test_a_run_promoted_under_its_own_operation_id_is_spent_too(
    large_workspace: tuple[Path, dict[str, str]], plugins: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Promoted under any operation id, the run is not rebuilt; the receipt is replayed.

    Rebuilding would overwrite the journal and predictions of a run whose
    artifact the committed release still points to.
    """
    root, prepared = large_workspace
    snapshot = prepared["csv_snapshot"]
    contract = _contract(root, snapshot, FACTORY_PLUGIN)
    policy = demo_policy()
    run_experiment(root, contract, policy, snapshot, "custom-op-run")
    receipt = promote_run(root, contract, policy, "custom-op-run", "release-42")
    assert receipt.activated
    monkeypatch.setattr(runner, "_FRESH_FACTORY_RUNS", {})  # the worker restarted
    again = run_experiment(root, contract, policy, snapshot, "custom-op-run")
    assert RunJournal(root / "control.sqlite").status("custom-op-run")["attempts"] == 1
    assert receipt.candidate is not None
    assert again.artifact_sha256 == receipt.candidate.artifact_sha256
    assert promote_run(root, contract, policy, "custom-op-run", "release-42") == receipt


def test_a_factory_plugin_run_is_promoted_only_from_fresh_evidence(
    demo_workspace: tuple[Path, dict[str, str]], plugins: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Evidence this process just produced promotes; an earlier run's does not."""
    root, prepared = demo_workspace
    snapshot = prepared["csv_snapshot"]
    contract = _contract(root, snapshot, FACTORY_PLUGIN)
    policy = demo_policy()
    run_experiment(root, contract, policy, snapshot, "fresh-run")
    receipt = promote_run(root, contract, policy, "fresh-run")
    assert receipt.decision is not None

    run_experiment(root, contract, policy, snapshot, "earlier-run")
    # A new process (or one that did not produce the run) has no fresh evidence.
    monkeypatch.setattr(runner, "_FRESH_FACTORY_RUNS", {})
    with pytest.raises(ValueError, match="factory_plugin"):
        promote_run(root, contract, policy, "earlier-run")
    # Running it again produces fresh evidence, which promotes.
    run_experiment(root, contract, policy, snapshot, "earlier-run")
    assert promote_run(root, contract, policy, "earlier-run").decision is not None
