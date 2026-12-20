import json
from pathlib import Path
from typing import Literal, NoReturn

import duckdb
import numpy as np
import pandas as pd
import pytest
from ml_adapters.control import RunJournal
from ml_adapters.tabular import TabularStore
from ml_contracts import AlgorithmSpec, DatasetSpec, ModelContract
from ml_delivery.models import public_model, public_policy
from ml_delivery.public_data import freeze_public
from ml_delivery.tabular_runner import run_tabular
from ml_framework.data import split_dataset
from ml_framework.tabular import (
    ClusterTraining,
    RegressionTraining,
    fit_clustering,
    fit_regression,
    make_clusterer,
    make_regressor,
    score_clustering,
    score_regression,
)
from ml_framework.tabular_outputs import tabular_digest
from pydantic import ValidationError
from sklearn.pipeline import Pipeline

Task = Literal["regression", "clustering"]


def fixture(task: Task = "regression") -> tuple[DatasetSpec, pd.DataFrame]:
    """A 120-row dataset with numeric and categorical features (and a target for regression)."""
    rng = np.random.default_rng(12)
    rows = 120
    x = rng.normal(size=rows)
    frame = pd.DataFrame(
        {
            "row_id": np.arange(rows),
            "x": x,
            "z": rng.normal(size=rows),
            "category": rng.choice(["a", "b", "c"], size=rows),
        }
    )
    if task == "regression":
        frame["target"] = 3 * x + 0.2 * frame.z + (frame.category == "a") + rng.normal(0, 0.1, rows)
    columns: list[dict[str, str]] = [
        {
            "name": name,
            "dtype": "integer" if name == "row_id" else "string" if name == "category" else "float",
        }
        for name in map(str, frame.columns)
    ]
    if task == "regression":
        columns[-1]["availability"] = "after_outcome"
    spec = DatasetSpec.model_validate_json(
        json.dumps(
            {
                "dataset_id": "test-" + task,
                "columns": columns,
                "features": ["x", "z", "category"],
                "target": "target" if task == "regression" else None,
                "primary_key": ["row_id"],
                "split": {"strategy": "ordered"},
            }
        )
    )
    return spec, frame


def prepare(root: Path, task: Task) -> tuple[DatasetSpec, pd.DataFrame, dict[str, str]]:
    """Freeze :func:`fixture`'s rows under ``root`` as file and database snapshots."""
    spec, frame = fixture(task)
    prepared = freeze_public(
        root, spec, frame, {"fixture": task}, pd.Timestamp("2020-01-01", tz="UTC").to_pydatetime()
    )
    return spec, frame, prepared


def _fit(
    frame: pd.DataFrame, model: ModelContract, task: Task
) -> RegressionTraining | ClusterTraining:
    """Fit ``model`` on ``frame`` with the task's own trainer."""
    return fit_regression(frame, model) if task == "regression" else fit_clustering(frame, model)


def _score(
    training: RegressionTraining | ClusterTraining, frame: pd.DataFrame, model: ModelContract
) -> pd.DataFrame:
    """Score ``frame`` with the fitted model of ``training``."""
    if isinstance(training, RegressionTraining):
        return score_regression(training.model, frame, model)
    return score_clustering(training.model, frame, model)


def _pipeline(training: RegressionTraining | ClusterTraining) -> Pipeline:
    """The fitted scikit-learn pipeline behind ``training``."""
    assert isinstance(training.model, Pipeline)
    return training.model


@pytest.mark.parametrize(
    "algorithm", ["ridge", "random-forest-regressor", "kmeans", "minibatch-kmeans"]
)
def test_task_algorithms_share_runner_and_file_database_parity(
    tmp_path: Path, algorithm: str
) -> None:
    """Every task's algorithms run through one runner with file/database parity."""
    task: Task = "clustering" if "kmeans" in algorithm else "regression"
    spec, _, prepared = prepare(tmp_path, task)
    model = public_model(spec, algorithm)
    policy = public_policy(model, min_events=20) if task == "regression" else None
    first = run_tabular(tmp_path, model, prepared["database_snapshot"], "database", policy)
    second = run_tabular(tmp_path, model, prepared["csv_snapshot"], "csv", policy)
    assert first.split_digest == second.split_digest
    assert first.prediction_digest == second.prediction_digest
    assert first.prediction_rows == 120
    assert first.training_rows + first.validation_rows + first.audit_rows_reserved == 120
    assert first.artifact_sha256 == second.artifact_sha256
    assert run_tabular(tmp_path, model, prepared["database_snapshot"], "database", policy) == first
    assert RunJournal(tmp_path / "control.sqlite").status("database")["attempts"] == 1
    if task == "regression":
        assert first.candidate is not None and first.baseline is not None
        assert first.candidate.score < first.baseline.score
        assert first.decision is not None and first.decision.status == "eligible"
        assert first.cluster_diagnostics is None
    else:
        assert first.selection_status == "disabled"
        assert first.candidate is None and first.baseline is None and first.decision is None
        assert first.cluster_diagnostics is not None
        assert sum(first.cluster_diagnostics.training_cluster_sizes.values()) == first.training_rows
    assert not (tmp_path / "active-model.json").exists()


@pytest.mark.parametrize("task", ["regression", "clustering"])
def test_preprocessing_is_fitted_only_on_training_rows(task: Task) -> None:
    """Scaling statistics come from the training rows only."""
    spec, frame = fixture(task)
    frame.loc[frame.row_id >= 72, "x"] += 10000
    model = public_model(spec, "ridge" if task == "regression" else "kmeans")
    fitted = _fit(frame, model, task)
    scaler = (
        _pipeline(fitted)
        .named_steps["features"]
        .named_transformers_["numeric"]
        .named_steps["scale"]
    )
    assert np.allclose(scaler.mean_, fitted.split.train[["x", "z"]].mean())
    assert not np.allclose(scaler.mean_, frame[["x", "z"]].mean())
    if task == "regression":
        assert len(_score(fitted, frame.drop(columns="target"), model)) == 120
    else:
        assert len(_score(fitted, frame, model)) == 120


@pytest.mark.parametrize("task", ["regression", "clustering"])
def test_validation_changes_do_not_change_fitted_model(task: Task) -> None:
    """Changing validation (or later) rows leaves the fitted model unchanged."""
    spec, frame = fixture(task)
    model = public_model(spec, "ridge" if task == "regression" else "kmeans")
    before = _fit(frame, model, task)
    changed = frame.copy()
    changed.loc[changed.row_id >= 72, "x"] += 1000
    if task == "regression":
        changed.loc[changed.row_id >= 72, "target"] -= 500
    after = _fit(changed, model, task)
    pd.testing.assert_frame_equal(_score(before, frame, model), _score(after, frame, model))
    if task == "clustering":
        assert isinstance(before, ClusterTraining) and isinstance(after, ClusterTraining)
        assert before.diagnostics == after.diagnostics


@pytest.mark.parametrize("task", ["regression", "clustering"])
def test_missing_unseen_features_supported(task: Task) -> None:
    """Missing values and unseen categories are scored, and unseen ones are not learned."""
    spec, frame = fixture(task)
    data = spec.model_dump(mode="json")
    for column in data["columns"]:
        if column["name"] in ("x", "category"):
            column["nullable"] = True
    spec = DatasetSpec.model_validate_json(json.dumps(data))
    frame.loc[0, "x"] = np.nan
    frame.loc[0, "category"] = None
    frame.loc[73, "category"] = "unseen"
    model = public_model(spec, "ridge" if task == "regression" else "kmeans")
    fit = _fit(frame, model, task)
    values = _score(fit, frame, model)
    assert len(values) == 120
    categories = (
        _pipeline(fit)
        .named_steps["features"]
        .named_transformers_["categorical"]
        .named_steps["encode"]
        .categories_[0]
    )
    assert "unseen" not in categories


@pytest.mark.parametrize(
    "algorithm", ["ridge", "random-forest-regressor", "kmeans", "minibatch-kmeans"]
)
def test_task_parameters_reject_unknown_or_unbounded_threads(algorithm: str) -> None:
    """Unknown parameters and an unbounded thread count are refused for every task."""
    task: Task = "clustering" if "kmeans" in algorithm else "regression"
    spec, _ = fixture(task)
    contract = public_model(spec, algorithm)
    data = contract.algorithm.model_dump(mode="json")
    data["parameters"] = {"n_jobs": 8}
    with pytest.raises(ValidationError):
        algorithm_spec = AlgorithmSpec.model_validate_json(json.dumps(data))
        if task == "clustering":
            make_clusterer(algorithm_spec, spec)
        else:
            make_regressor(algorithm_spec, spec)


def test_ordered_split_preserves_integer_sequence_and_shuffle_invariance() -> None:
    """Ordered split preserves integer sequence and shuffle invariance."""
    spec, frame = fixture()
    first = split_dataset(frame, spec)
    second = split_dataset(frame.sample(frac=1, random_state=7), spec)
    assert first.digest == second.digest
    assert first.train.row_id.max() < first.validation.row_id.min()
    assert first.validation.row_id.max() < first.test.row_id.min()
    assert first.train.row_id.tolist() == list(range(72))
    data = spec.model_dump(mode="json")
    data["columns"][0]["dtype"] = "string"
    with pytest.raises(ValidationError, match="integer sequence"):
        DatasetSpec.model_validate_json(json.dumps(data))


@pytest.mark.parametrize("task", ["regression", "clustering"])
def test_interrupted_outputs_reconcile_and_tampering_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: Task
) -> None:
    """An interrupted run recovers its committed outputs; tampered outputs or artifacts fail."""
    spec, _, prepared = prepare(tmp_path, task)
    model = public_model(spec, "ridge" if task == "regression" else "kmeans")
    policy = public_policy(model, min_events=20) if task == "regression" else None
    original = RunJournal.finish

    def interrupted(*args: object, **kwargs: object) -> NoReturn:
        """Fail every run completion."""
        raise RuntimeError("injected interruption")

    monkeypatch.setattr(RunJournal, "finish", interrupted)
    with pytest.raises(RuntimeError, match="injected"):
        run_tabular(tmp_path, model, prepared["csv_snapshot"], "recover", policy)
    monkeypatch.setattr(RunJournal, "finish", original)
    result = run_tabular(tmp_path, model, prepared["csv_snapshot"], "recover", policy)
    journal = RunJournal(tmp_path / "control.sqlite")
    assert journal.status("recover")["attempts"] == 2
    with journal._connect() as db:
        ((attempt, payload),) = db.execute(
            "SELECT attempt, payload FROM run_inventories WHERE run_id='recover'"
        ).fetchall()
    assert attempt == 2
    assert json.loads(payload)["result_digest"] == result.digest()
    store = TabularStore(tmp_path / "analytics.duckdb", task)
    rows = store.read(model.model_id, model.model_version, "recover")
    assert len(rows) == 120
    assert tabular_digest(rows, task) == result.prediction_digest
    with duckdb.connect(str(store.database)) as conn:
        conn.execute(
            f"DELETE FROM {task}_rows WHERE row_key=(SELECT min(row_key) FROM {task}_rows)"  # nosec B608 - task is a test literal
        )
    with pytest.raises(ValueError, match="no longer matches"):
        run_tabular(tmp_path, model, prepared["csv_snapshot"], "recover", policy)
    (tmp_path / "artifacts" / (result.artifact_sha256 + ".joblib")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="artifact bytes"):
        run_tabular(tmp_path, model, prepared["csv_snapshot"], "recover", policy)


@pytest.mark.parametrize("task", ["regression", "clustering"])
def test_atomic_output_and_conflicting_retry(tmp_path: Path, task: Task) -> None:
    """A failed output write leaves nothing behind; a conflicting retry is refused."""
    store = TabularStore(tmp_path / "data.duckdb", task)
    value = "prediction" if task == "regression" else "cluster_id"
    rows = pd.DataFrame({"row_key": ["a", "b"], value: [1, 2]})
    with duckdb.connect(str(store.database)) as conn:
        conn.execute(f"CREATE UNIQUE INDEX injected ON {task}_rows(model_id,run_id)")
    with pytest.raises(duckdb.ConstraintException):
        store.write("m", "v1", "r1", rows)
    with duckdb.connect(str(store.database)) as conn:
        assert conn.execute(f"SELECT count(*) FROM {task}_sets").fetchall() == [(0,)]  # nosec B608 - task is a test literal
        assert conn.execute(f"SELECT count(*) FROM {task}_rows").fetchall() == [(0,)]  # nosec B608 - task is a test literal
        conn.execute("DROP INDEX injected")
    digest = store.write("m", "v1", "r1", rows)
    assert store.write("m", "v1", "r1", rows) == digest
    changed = rows.copy()
    changed.loc[0, value] = 3
    with pytest.raises(ValueError, match="conflict"):
        store.write("m", "v1", "r1", changed)


def test_clustering_rejects_labels_and_regression_requires_policy(tmp_path: Path) -> None:
    """Clustering rejects labels and regression requires policy."""
    spec, frame, prepared = prepare(tmp_path, "regression")
    with pytest.raises(ValueError, match="policy"):
        run_tabular(tmp_path, public_model(spec, "ridge"), prepared["csv_snapshot"], "no-policy")
    with pytest.raises(ValueError, match="no labels"):
        run_tabular(tmp_path, public_model(spec, "kmeans"), prepared["csv_snapshot"], "labels")


@pytest.mark.parametrize(
    "task,value",
    [
        ("regression", np.nan),
        ("regression", np.inf),
        ("clustering", -1),
        ("clustering", 1.5),
        ("clustering", True),
    ],
)
def test_invalid_outputs_are_rejected(task: Task, value: float) -> None:
    """Non-finite predictions and negative, fractional or boolean cluster ids are refused."""
    column = "prediction" if task == "regression" else "cluster_id"
    with pytest.raises(ValueError):
        tabular_digest(pd.DataFrame({"row_key": ["a"], column: [value]}), task)
