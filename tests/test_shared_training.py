"""Compare each trainer with the unchanged parent and independent validation calculations."""

import json
import math
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from ml_contracts import DatasetSpec, ModelContract
from ml_delivery.models import public_model
from ml_framework.algorithm_catalog import resolve
from ml_framework.tabular import fit_clustering, fit_regression, score_clustering, score_regression
from ml_framework.training import fit_binary, score_binary

REFERENCE = json.loads((Path(__file__).parent / "fixtures/shared_training.json").read_text())
ALGORITHMS = ("logistic-regression", "ridge", "kmeans")


def sample(name: str) -> tuple[ModelContract, pd.DataFrame]:
    """Cross integer sorting boundaries with a held-out category and missing numbers."""
    i = np.arange(60)
    frame = pd.DataFrame(
        {
            "id": i,
            "amount": np.where(i % 11 == 0, np.nan, (17 * i % 67) / 4),
            "segment": ["D" if n >= 36 and n % 7 == 0 else "ABC"[n % 3] for n in i],
        }
    )
    columns = [
        {"name": "id", "dtype": "integer"},
        {"name": "amount", "dtype": "float", "nullable": True},
        {"name": "segment", "dtype": "string"},
    ]
    if name != "kmeans":
        binary = name == "logistic-regression"
        columns.append(
            {
                "name": "outcome",
                "dtype": "integer" if binary else "float",
                "availability": "after_outcome",
            }
        )
        frame["outcome"] = (
            ((i * 7 % 13 < 4) | (i % 9 == 0)).astype(int)
            if binary
            else (i % 8 + (i % 5) ** 2 + 20 * (i % 13 == 0)).astype(float)
        )
    spec = DatasetSpec.model_validate_json(
        json.dumps(
            {
                "dataset_id": "training-panel",
                "columns": columns,
                "features": ["segment", "amount"],
                "primary_key": ["id"],
                "target": None if name == "kmeans" else "outcome",
                "split": {"strategy": "ordered"},
            }
        )
    )
    return public_model(spec, name), frame.sample(frac=1, random_state=224)


def equal(actual: float, reference: float) -> None:
    """Treat nonfinite results as failures even if the reference was invalid."""
    assert math.isfinite(actual) and math.isfinite(reference)
    assert actual == pytest.approx(reference, rel=0, abs=1e-12)


def check_rows(rows: pd.DataFrame, reference: dict[str, Any]) -> None:
    """Check positional identity and discrete results exactly before comparing floats."""
    assert rows.columns.tolist() == reference["columns"]
    assert rows.dtypes.astype(str).tolist() == reference["dtypes"]
    for row, expected in zip(
        rows.itertuples(index=False, name=None), reference["rows"], strict=True
    ):
        for value, target, dtype in zip(row, expected, reference["dtypes"], strict=True):
            if dtype == "float64":
                equal(value, target)
            else:
                assert value == target


@pytest.mark.parametrize("name", ALGORITHMS)
def test_reference(name: str) -> None:
    """Compare all predictions, split membership, validation scores and training diagnostics."""
    contract, frame = sample(name)
    ref = REFERENCE[name]
    assert contract.digest() == ref["model"]
    entry, task = resolve(name, contract.algorithm.task)
    assert dict(entry.defaults[task]) == ref["defaults"]
    assert dict(contract.algorithm.parameters) == ref["parameters"]
    inputs = frame.drop(columns="outcome", errors="ignore").iloc[::-1, ::-1]
    fitted: Any
    if name == "kmeans":
        fitted = fit_clustering(frame, contract)
        rows = score_clustering(fitted.model, inputs, contract)
        diagnostics = fitted.diagnostics.model_dump(mode="json")
        expected = ref["diagnostics"]
        assert diagnostics.keys() == expected.keys()
        for key in ("training_inertia", "training_silhouette"):
            equal(diagnostics[key], expected[key])
        for key in ("schema_version", "silhouette_rows", "training_cluster_sizes"):
            assert diagnostics[key] == expected[key]
        means = diagnostics["training_feature_means"]
        assert means.keys() == expected["training_feature_means"].keys()
        for group, stats in means.items():
            assert stats.keys() == {"amount"}
            equal(stats["amount"], expected["training_feature_means"][group]["amount"])
    else:
        binary = name == "logistic-regression"
        if binary:
            fitted = fit_binary(frame, contract)
            rows = score_binary(fitted.model, inputs, contract)
            baseline = score_binary(fitted.baseline, inputs, contract)
        else:
            fitted = fit_regression(frame, contract)
            rows = score_regression(fitted.model, inputs, contract)
            baseline = score_regression(fitted.baseline, inputs, contract)
        equal(fitted.validation_score, ref["validation"][0])
        equal(fitted.baseline_score, ref["validation"][1])
        assert rows.row_key.equals(baseline.row_key)
        assert baseline.drop(columns="row_key").drop_duplicates().shape[0] == 1
        for value, target in zip(baseline.iloc[0, 1:], ref["baseline"], strict=True):
            equal(value, target)
        y = frame.sort_values("id").outcome.to_numpy()
        if binary:
            assert rows.predicted_label.tolist() == (rows.probability >= 0.5).astype(int).tolist()
            probabilities = rows.probability.to_numpy()[36:48]
            observed = y[36:48]
            precision = [observed[probabilities >= p].mean() for p in probabilities[observed == 1]]
            equal(fitted.validation_score, float(np.mean(precision)))
            equal(fitted.baseline_score, float(observed.mean()))
            equal(baseline.probability.iloc[0], float(y[:36].mean()))
        else:
            median = float(np.median(y[:36]))
            equal(baseline.prediction.iloc[0], median)
            equal(fitted.baseline_score, float(np.mean(abs(y[36:48] - median))))
            equal(
                fitted.validation_score,
                float(np.mean(abs(y[36:48] - rows.prediction.to_numpy()[36:48]))),
            )
    check_rows(rows, ref)
    assert fitted.split.digest == ref["split"]
    assert fitted.split.train.id.tolist() == list(range(36))
    assert fitted.split.validation.id.tolist() == list(range(36, 48))
    assert fitted.split.test.id.tolist() == list(range(48, 60))


def test_reference_rejects_drift() -> None:
    """Reject misaligned rows and numeric changes outside the declared tolerance."""
    ref = REFERENCE["ridge"]
    rows = pd.DataFrame(ref["rows"], columns=ref["columns"])
    check_rows(rows, ref)
    with pytest.raises(AssertionError):
        check_rows(rows.iloc[::-1], ref)
    rows.loc[2, "prediction"] = ref["rows"][2][1] + 1e-10
    with pytest.raises(AssertionError):
        check_rows(rows, ref)


@pytest.mark.parametrize("name", ALGORITHMS)
def test_one_training_path(name: str) -> None:
    """Verify every task fits its pipeline once and scores without fitting again."""
    from ml_framework import training_steps
    from sklearn.pipeline import Pipeline
    from threadpoolctl import threadpool_info, threadpool_limits

    fits: list[pd.DataFrame] = []
    original = Pipeline.fit

    def track(pipeline: Pipeline, rows: pd.DataFrame, *args: Any, **kwargs: Any) -> Pipeline:
        """Count the actual candidate fits and check their thread limits."""
        if "estimator" in pipeline.named_steps:
            assert all(pool["num_threads"] == 1 for pool in threadpool_info())
            fits.append(rows.copy())
        return original(pipeline, rows, *args, **kwargs)

    contract, frame = sample(name)
    with (
        threadpool_limits(limits=2),
        patch.object(Pipeline, "fit", track),
        patch.object(
            training_steps, "feature_pipeline", wraps=training_steps.feature_pipeline
        ) as build,
        patch.object(training_steps, "fit_features", wraps=training_steps.fit_features) as fit,
        patch.object(
            training_steps, "scoring_inputs", wraps=training_steps.scoring_inputs
        ) as score,
    ):
        if name == "kmeans":
            score_clustering(fit_clustering(frame, contract).model, frame, contract)
        elif name == "ridge":
            score_regression(fit_regression(frame, contract).model, frame, contract)
        else:
            score_binary(fit_binary(frame, contract).model, frame, contract)
        build.assert_called_once()
        fit.assert_called_once()
        score.assert_called_once()
        features = fit.call_args.args[0]
        assert features.columns.tolist() == ["segment", "amount"]
        assert len(features) == 36
        assert len(fits) == 1
        pd.testing.assert_frame_equal(fits[0], features)


@pytest.mark.parametrize("name", ALGORITHMS)
@pytest.mark.parametrize("start", [36, 48])
def test_excluded_changes_do_not_fit(name: str, start: int) -> None:
    """Challenge fitted state on a fixed scoring panel, independent of evaluation changes."""
    contract, frame = sample(name)
    probe = frame.drop(columns="outcome", errors="ignore")
    altered = frame.copy()
    mask = altered.id.between(start, start + 11)
    altered.loc[mask, "amount"] = 1e6
    altered.loc[mask, "segment"] = "excluded"
    if name != "kmeans":
        altered.loc[mask, "outcome"] = 1 - altered.loc[mask, "outcome"]
    if name == "kmeans":
        clustering = fit_clustering(altered, contract)
        rows = score_clustering(clustering.model, probe, contract)
        equal(
            clustering.diagnostics.training_inertia,
            REFERENCE[name]["diagnostics"]["training_inertia"],
        )
    elif name == "ridge":
        regression = fit_regression(altered, contract)
        rows = score_regression(regression.model, probe, contract)
        equal(score_regression(regression.baseline, probe, contract).prediction.iloc[0], 8.5)
    else:
        binary = fit_binary(altered, contract)
        rows = score_binary(binary.model, probe, contract)
        equal(score_binary(binary.baseline, probe, contract).probability.iloc[0], 15 / 36)
    check_rows(rows, REFERENCE[name])


def test_fit_failure_stops_following_steps() -> None:
    """A failed training fit must never proceed to a fallback fit."""
    from ml_framework import training_steps

    def fail(frame: pd.DataFrame) -> None:
        """Simulate a failed estimator fit."""
        raise ValueError("training failed")

    def unexpected(frame: pd.DataFrame) -> None:
        """Expose any attempt to continue training."""
        pytest.fail("continued after failure")

    with pytest.raises(ValueError, match="training failed"):
        training_steps.fit_features(pd.DataFrame({"x": [1.0]}), fail, unexpected)


class BareClusterer:
    """A plain clusterer that accepts no labels and returns nothing from fit."""

    def fit(self, frame: pd.DataFrame) -> None:
        """Check that only the projected training frame reaches the fit."""
        assert frame.columns.tolist() == ["segment", "amount"]
        assert len(frame) == 36
        self.inertia_ = 0.0

    def predict(self, frame: pd.DataFrame) -> np.ndarray[Any, Any]:
        """Assign every row to the same cluster so silhouette is undefined."""
        return np.zeros(len(frame), dtype=np.int64)


def custom_clusters(spec: Any, dataset: DatasetSpec) -> object:
    """Exercise an unwrapped clusterer and nonstandard pipeline step names."""
    from sklearn.cluster import KMeans
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer

    if spec.algorithm_id == "bare":
        return BareClusterer()

    def transform(frame: pd.DataFrame) -> pd.DataFrame:
        """Use a nondefault index to make position and label indexing distinct."""
        assert frame.columns.tolist() == ["segment", "amount"]
        result = frame[["amount"]].fillna(0.0)
        result.index = 100 + 2 * np.arange(len(frame))
        return result

    return Pipeline(
        [
            ("custom", FunctionTransformer(transform)),
            ("groups", KMeans(n_clusters=2, random_state=42, n_init=3)),
        ]
    )


@pytest.mark.parametrize("name", ["bare", "custom"])
def test_factory_controls_its_own_transforms(name: str) -> None:
    """Exercise a plain estimator and positional diagnostics on a custom pipeline."""
    from ml_framework.model_registry import (
        AlgorithmRegistration,
        register_algorithm,
        unregister_algorithm,
    )

    contract, frame = sample("kmeans")
    payload = contract.model_dump(mode="json")
    payload["algorithm"]["algorithm_id"] = name
    model = ModelContract.model_validate_json(json.dumps(payload))
    with pytest.deprecated_call():
        register_algorithm(
            AlgorithmRegistration(algorithm_id=name, task="clustering", factory=custom_clusters)
        )
    try:
        fitted = fit_clustering(frame, model)
        diagnostic = fitted.diagnostics
        assert sum(diagnostic.training_cluster_sizes.values()) == 36
        assert len(score_clustering(fitted.model, frame, model)) == 60
        if name == "bare":
            assert diagnostic.training_silhouette is None and diagnostic.silhouette_rows == 0
        else:
            assert diagnostic.training_silhouette is not None and diagnostic.silhouette_rows == 36
    finally:
        unregister_algorithm(name)


def test_training_change_moves_predictions() -> None:
    """Confirm the fixed scoring panel detects a change to the training targets."""
    contract, frame = sample("ridge")
    changed = frame.copy()
    changed.loc[changed.id < 36, "outcome"] += 10
    ref = REFERENCE["ridge"]
    fitted = fit_regression(changed, contract)
    rows = score_regression(fitted.model, frame, contract)
    for value, original in zip(rows.prediction, ref["rows"], strict=True):
        equal(value, original[1] + 10)
