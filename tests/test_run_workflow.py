import json
import sqlite3
from pathlib import Path

import duckdb
import numpy as np
import pytest
from ml_adapters import SnapshotStore
from ml_adapters.artifacts import ArtifactStore
from ml_adapters.control import RunJournal, coordinator_lock
from ml_adapters.predictions import PredictionStore
from ml_delivery.demo import demo_model, demo_policy
from ml_delivery.runner import run_experiment
from ml_framework import split_dataset
from ml_framework.algorithms import make_classifier
from pydantic import ValidationError
from sklearn.pipeline import Pipeline


def test_two_algorithms_and_data_backends_share_runner(
    demo_workspace: tuple[Path, dict[str, str]],
) -> None:
    root, prepared = demo_workspace
    snapshots = SnapshotStore(root / "snapshots")
    spec = snapshots.load(prepared["csv_snapshot"])[0].spec
    policy = demo_policy(min_events=10)
    for algorithm in ("logistic-regression", "random-forest"):
        contract = demo_model(spec, algorithm)
        csv = run_experiment(root, contract, policy, prepared["csv_snapshot"], algorithm + "-csv")
        sql = run_experiment(
            root, contract, policy, prepared["database_snapshot"], algorithm + "-db"
        )
        assert csv.logical_data_digest == sql.logical_data_digest
        assert csv.split_digest == sql.split_digest
        assert csv.candidate.score == pytest.approx(sql.candidate.score, abs=1e-12)
        assert csv.prediction_digest == sql.prediction_digest
        assert csv.artifact_sha256 == sql.artifact_sha256
        assert csv.prediction_rows == 180
        assert csv.training_rows + csv.validation_rows + csv.audit_rows_reserved == 180
        assert csv.candidate.score > csv.baseline.score
        assert csv.decision.status == "eligible"
        assert not (root / "active-model.json").exists()
        before = PredictionStore(root / "analytics.duckdb").read(
            csv.model_id, csv.model_version, csv.run_id
        )
        cached = run_experiment(root, contract, policy, prepared["csv_snapshot"], csv.run_id)
        assert cached == csv
        assert RunJournal(root / "control.sqlite").status(csv.run_id)["attempts"] == 1
        after = PredictionStore(root / "analytics.duckdb").read(
            csv.model_id, csv.model_version, csv.run_id
        )
        assert len(before) == len(after) == 180


def test_preprocessing_fits_only_training_rows(demo_workspace: tuple[Path, dict[str, str]]) -> None:
    """Preprocessing fits only training rows."""
    root, prepared = demo_workspace
    manifest, frame = SnapshotStore(root / "snapshots").load(prepared["csv_snapshot"])
    contract = demo_model(manifest.spec)
    result = run_experiment(
        root, contract, demo_policy(min_events=10), prepared["csv_snapshot"], "fit-only-train"
    )
    fitted = ArtifactStore(root / "artifacts").load_trusted(result.artifact_sha256)
    assert isinstance(fitted, Pipeline)
    split = split_dataset(frame, manifest.spec)
    scale = fitted.named_steps["features"].named_transformers_["numeric"].named_steps["scale"]
    assert np.allclose(scale.mean_, split.train[["usage", "value"]].mean().to_numpy())
    assert not np.allclose(scale.mean_, frame[["usage", "value"]].mean().to_numpy())


def test_run_identity_rejects_changed_config(demo_workspace: tuple[Path, dict[str, str]]) -> None:
    root, prepared = demo_workspace
    spec = SnapshotStore(root / "snapshots").load(prepared["csv_snapshot"])[0].spec
    run_experiment(
        root, demo_model(spec), demo_policy(min_events=10), prepared["csv_snapshot"], "same-id"
    )
    with pytest.raises(ValueError, match="already binds"):
        run_experiment(
            root,
            demo_model(spec, "random-forest"),
            demo_policy(min_events=10),
            prepared["csv_snapshot"],
            "same-id",
        )


def test_interruption_after_prediction_commit_reconciles_without_duplicates(
    demo_workspace: tuple[Path, dict[str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, prepared = demo_workspace
    spec = SnapshotStore(root / "snapshots").load(prepared["csv_snapshot"])[0].spec
    original = RunJournal.finish

    def interrupted(*args: object, **kwargs: object) -> None:
        raise RuntimeError("injected interruption after output commit")

    monkeypatch.setattr(RunJournal, "finish", interrupted)
    with pytest.raises(RuntimeError, match="injected interruption"):
        run_experiment(
            root, demo_model(spec), demo_policy(min_events=10), prepared["csv_snapshot"], "recover"
        )
    assert RunJournal(root / "control.sqlite").status("recover")["state"] == "failed"
    monkeypatch.setattr(RunJournal, "finish", original)
    result = run_experiment(
        root, demo_model(spec), demo_policy(min_events=10), prepared["csv_snapshot"], "recover"
    )
    assert RunJournal(root / "control.sqlite").status("recover")["attempts"] == 2
    assert result.prediction_rows == 180
    assert (
        len(
            PredictionStore(root / "analytics.duckdb").read(
                result.model_id, result.model_version, result.run_id
            )
        )
        == 180
    )


def test_unknown_algorithm_or_params_fail_before_success(
    demo_workspace: tuple[Path, dict[str, str]],
) -> None:
    root, prepared = demo_workspace
    spec = SnapshotStore(root / "snapshots").load(prepared["csv_snapshot"])[0].spec
    contract = demo_model(spec)
    data = contract.algorithm.model_dump(mode="json")
    data["parameters"] = {"unknown_parameter": 1}
    with pytest.raises(ValidationError):
        make_classifier(type(contract.algorithm).model_validate_json(json.dumps(data)), spec)
    data["parameters"] = {"n_jobs": 4}
    data["algorithm_id"] = "sklearn.random-forest"
    with pytest.raises(ValidationError):
        make_classifier(type(contract.algorithm).model_validate_json(json.dumps(data)), spec)


def test_tampered_model_is_rejected_on_cached_run(
    demo_workspace: tuple[Path, dict[str, str]],
) -> None:
    root, prepared = demo_workspace
    spec = SnapshotStore(root / "snapshots").load(prepared["csv_snapshot"])[0].spec
    contract = demo_model(spec)
    result = run_experiment(
        root, contract, demo_policy(min_events=10), prepared["csv_snapshot"], "tamper"
    )
    (root / "artifacts" / f"{result.artifact_sha256}.joblib").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="artifact bytes"):
        run_experiment(
            root, contract, demo_policy(min_events=10), prepared["csv_snapshot"], "tamper"
        )


def test_prediction_transaction_rolls_back_header_on_insert_failure(tmp_path: Path) -> None:
    """Prediction transaction rolls back header on insert failure."""
    import pandas as pd

    database = tmp_path / "predictions.duckdb"
    store = PredictionStore(database)
    rows = pd.DataFrame(
        {"row_key": ["a", "b"], "predicted_label": [0, 1], "probability": [0.1, 0.9]}
    )
    with duckdb.connect(str(database)) as conn:
        conn.execute("CREATE UNIQUE INDEX injected_constraint ON prediction_rows(model_id, run_id)")
    with pytest.raises(duckdb.ConstraintException):
        store.write("demo", "v1", "r1", rows)
    with duckdb.connect(str(database)) as conn:
        assert conn.execute("SELECT count(*) FROM prediction_sets").fetchall() == [(0,)]
        assert conn.execute("SELECT count(*) FROM prediction_rows").fetchall() == [(0,)]
        conn.execute("DROP INDEX injected_constraint")
    digest = store.write("demo", "v1", "r1", rows)
    assert store.write("demo", "v1", "r1", rows) == digest
    changed = rows.copy()
    changed.loc[0, "probability"] = 0.2
    with pytest.raises(ValueError, match="conflict"):
        store.write("demo", "v1", "r1", changed)
    assert store.read("demo", "v1", "r1").probability.tolist() == [0.1, 0.9]


def test_coordinator_lock_blocks_second_job(tmp_path: Path) -> None:
    with coordinator_lock(tmp_path):
        with pytest.raises(RuntimeError, match="another job"):
            with coordinator_lock(tmp_path):
                pass


def test_journal_rejects_unknown_migration_and_records_abandoned_attempt(tmp_path: Path) -> None:
    database = tmp_path / "control.sqlite"
    journal = RunJournal(database)
    assert journal.begin("run-1", "binding").attempt == 1
    assert journal.begin("run-1", "binding").attempt == 2
    journal.fail("run-1", 2, "injected error")
    with sqlite3.connect(database) as conn:
        assert conn.execute("SELECT state FROM attempts ORDER BY attempt").fetchall() == [
            ("failed",),
            ("failed",),
        ]
        conn.execute("PRAGMA user_version=999")
    with pytest.raises(ValueError, match="unsupported"):
        RunJournal(database)


def test_missing_and_unseen_categories_and_unlabeled_scoring() -> None:
    """Missing and unseen categories and unlabeled scoring."""
    from ml_delivery.demo import synthetic_dataset
    from ml_framework.training import fit_binary, score_binary

    spec, frame = synthetic_dataset(180)
    data = spec.model_dump(mode="json")
    for column in data["columns"]:
        if column["name"] in ("usage", "segment"):
            column["nullable"] = True
    spec = type(spec).model_validate_json(json.dumps(data))
    split = split_dataset(frame, spec)
    train_id = int(split.train.account_id.iloc[0])
    validation_id = int(split.validation.account_id.iloc[0])
    frame.loc[frame.account_id == train_id, "usage"] = np.nan
    frame.loc[frame.account_id == train_id, "segment"] = None
    frame.loc[frame.account_id == validation_id, "segment"] = "validation-only-category"
    contract = demo_model(spec)
    fitted = fit_binary(frame, contract)
    scored = score_binary(fitted.model, frame.drop(columns="renewed"), contract)
    assert len(scored) == len(frame)
    assert np.isfinite(scored.probability).all()
    assert isinstance(fitted.model, Pipeline)
    categories = (
        fitted.model.named_steps["features"]
        .named_transformers_["categorical"]
        .named_steps["encode"]
        .categories_[0]
    )
    assert "validation-only-category" not in categories
