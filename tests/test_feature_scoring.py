"""Serve previously unseen entities without inventing outcomes."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pandas as pd
import pytest
from ml_adapters.artifacts import ArtifactStore
from ml_adapters.predictions import PredictionStore
from ml_adapters.tabular import TabularStore
from ml_contracts import DatasetSpec, ModelContract
from ml_delivery import serving
from ml_delivery.demo import demo_model, demo_policy, synthetic_dataset
from ml_delivery.models import public_model, public_policy
from ml_delivery.public_data import freeze_public
from ml_delivery.releases import freeze_reference, promote_run
from ml_delivery.runner import run_experiment
from ml_delivery.serving import score_active
from ml_delivery.tabular_runner import run_tabular
from ml_framework.algorithms import Classifier
from ml_framework.data import keys, scoring_spec
from ml_framework.tabular import Regressor, score_regression
from ml_framework.training import score_binary


@pytest.mark.parametrize("binary", [True, False])
def test_unseen_accounts(tmp_path: Path, binary: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """A rejected drift leaves a reusable ID. Labels never influence a prediction."""
    spec, frame = synthetic_dataset(300)

    def snapshot(schema: DatasetSpec, rows: pd.DataFrame, name: str) -> str:
        return freeze_public(
            tmp_path, schema, rows, {"case": name}, datetime(2022, 1, 1, tzinfo=UTC)
        )["database_snapshot"]

    if binary:
        draft, policy = demo_model(spec), demo_policy(10)
    else:
        frame["renewed"] = (frame.usage * 30).astype(int)
        draft = public_model(spec, "ridge")
        policy = public_policy(draft, min_events=10)
    source = snapshot(spec, frame, "train")

    def fit(model: ModelContract, run: str) -> None:
        if binary:
            run_experiment(tmp_path, model, policy, source, run)
        else:
            run_tabular(tmp_path, model, source, run, policy)

    fit(draft, "base")
    model = freeze_reference(tmp_path, draft, policy, "base")
    fit(model, "fit")
    activated = promote_run(tmp_path, model, policy, "fit")
    assert activated.activated and activated.candidate
    batch = frame.head(8).assign(account_id=range(800, 808))
    features = batch.drop(columns="renewed")
    projected = scoring_spec(spec)
    drift = projected.model_copy(update={"features": tuple(reversed(projected.features))})
    bad = snapshot(drift, features, "drift")
    with pytest.raises(ValueError, match="schema"):
        score_active(tmp_path, model.model_id, bad, "serve")
    with sqlite3.connect(tmp_path / "control.sqlite") as conn:
        assert conn.execute(
            "SELECT count(*) FROM scoring_pins WHERE run_id='serve'"
        ).fetchone() == (0,)
    clean = snapshot(projected, features.iloc[::-1], "clean")
    result = score_active(tmp_path, model.model_id, clean, "serve")
    assert result.prediction_rows == 8
    assert score_active(tmp_path, model.model_id, clean, "serve") == result
    for i, target in enumerate([0, 1]):
        labeled = snapshot(spec, batch.assign(renewed=target), f"full-{i}")
        assert (
            score_active(tmp_path, model.model_id, labeled, f"full-{i}").prediction_digest
            == result.prediction_digest
        )
        with pytest.raises(ValueError, match="pins different"):
            score_active(tmp_path, model.model_id, labeled, "serve")

    db = tmp_path / "analytics.duckdb"
    loaded = ArtifactStore(tmp_path / "artifacts").load_object_trusted(
        activated.candidate.artifact_sha256
    )
    if binary:
        actual = PredictionStore(db).read(model.model_id, model.model_version, "serve")
        expected = score_binary(cast(Classifier, loaded), features, model)
    else:
        actual = TabularStore(db, "regression").read(model.model_id, model.model_version, "serve")
        expected = score_regression(cast(Regressor, loaded), features, model)
    assert sorted(actual.row_key) == sorted(keys(features, projected))
    pd.testing.assert_frame_equal(
        actual.sort_values("row_key").reset_index(drop=True),
        expected.sort_values("row_key").reset_index(drop=True),
        check_dtype=False,
        check_exact=True,
    )

    wrong = expected.copy()
    wrong.loc[0, "row_key"] = keys(frame.head(1), spec)[0]
    with monkeypatch.context() as patch:
        patch.setattr(PredictionStore if binary else TabularStore, "read", lambda *_: wrong)
        with pytest.raises(ValueError, match="keys"):
            score_active(tmp_path, model.model_id, clean, "serve")
    assert score_active(tmp_path, model.model_id, clean, "serve") == result
    with monkeypatch.context() as patch:
        patch.setattr(serving, "score_binary" if binary else "score_regression", lambda *_: wrong)
        with pytest.raises(ValueError, match="keys"):
            score_active(tmp_path, model.model_id, clean, "substitution")
    assert (
        score_active(tmp_path, model.model_id, clean, "substitution").prediction_digest
        == result.prediction_digest
    )
