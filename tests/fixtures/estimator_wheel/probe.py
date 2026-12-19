"""Run one qualification step in a disposable interpreter and workspace."""

import json
import math
import os
import sys
from dataclasses import replace
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import pandas as pd
import pytest
from ml_adapters.artifacts import ArtifactStore
from ml_adapters.control import RunJournal
from ml_adapters.tabular import TabularStore
from ml_contracts import DatasetSpec, ModelContract
from ml_delivery.models import public_model, public_policy
from ml_delivery.public_data import freeze_public
from ml_delivery.tabular_runner import TabularRunResult, run_tabular
from ml_framework import algorithm_catalog as catalog
from ml_framework import estimator_providers as providers
from ml_framework import model_registry
from ml_framework.tabular import fit_regression, score_regression
from ml_framework.tabular_outputs import tabular_digest
from sklearn.pipeline import Pipeline

EXPECTED = providers.Provider(
    "trial-shift", "regression", "trial-estimator", "1.0", "trial_estimator:Shift"
)


def admit(mode: str) -> None:
    """Check both the reviewed metadata and installed source location."""
    assert sys.flags.isolated and __debug__ and sys.prefix != sys.base_prefix
    assert "ML_PARENT_SENTINEL" not in os.environ
    dist = metadata.distribution(EXPECTED.owner)
    module = Path(str(dist.locate_file("trial_estimator.py"))).resolve()
    assert module.is_file() and module.is_relative_to(Path(sys.prefix).resolve())
    selected = replace(EXPECTED, version="2.0") if mode == "incompatible" else EXPECTED
    assert providers.inspect_providers() == (providers.Offer(selected, None),)
    with pytest.raises(ValueError, match="missing or changed"):
        providers.register_provider(
            replace(selected, version="0.9") if selected == EXPECTED else EXPECTED
        )
    assert "trial_estimator" not in sys.modules
    assert not catalog.runtime_entries() and not model_registry.artifact_classes()
    providers.register_provider(selected)
    assert Path(str(sys.modules["trial_estimator"].__file__)).resolve() == module


def panel() -> tuple[DatasetSpec, pd.DataFrame]:
    """Keep chronological positions and arithmetic independent of any saved scores."""
    spec = DatasetSpec.model_validate_json(
        json.dumps(
            {
                "dataset_id": "wheel-panel",
                "columns": [
                    {"name": "id", "dtype": "integer"},
                    {"name": "x", "dtype": "float"},
                    {"name": "y", "dtype": "float", "availability": "after_outcome"},
                ],
                "features": ["x"],
                "primary_key": ["id"],
                "target": "y",
                "split": {"strategy": "ordered"},
            }
        )
    )
    return spec, pd.DataFrame(
        {
            "id": range(80),
            "x": [float(i) for i in range(80)],
            "y": [float(100 + i) for i in range(80)],
        }
    )


def check_aliases(spec: DatasetSpec, frame: pd.DataFrame) -> None:
    """Preserve each saved bike-model spelling before comparing fitted predictions."""
    for name in ("ridge", "random-forest-regressor"):
        path = Path(__file__).resolve().parents[3] / "models/bike" / (name + ".json")
        algorithm = json.loads(path.read_text())["algorithm"]
        assert algorithm["algorithm_id"] == "sklearn." + name
        payload = public_model(spec, "ridge").model_dump(mode="json")
        payload["algorithm"] = algorithm
        old = ModelContract.model_validate_json(json.dumps(payload))
        algorithm["algorithm_id"] = catalog.resolve(old.algorithm.algorithm_id, "regression")[0].id
        current = ModelContract.model_validate_json(json.dumps(payload))
        assert old.digest() != current.digest()
        outputs = [
            score_regression(fit_regression(frame, m).model, frame, m) for m in (old, current)
        ]
        assert len(outputs[0]) == 80 and outputs[0].equals(outputs[1])


def verify_rows(
    root: Path,
    result: TabularRunResult,
    model: ModelContract,
    frame: pd.DataFrame,
    rows: pd.DataFrame,
    shift: int,
) -> None:
    """Recompute every keyed prediction from training positions and read the saved pipeline."""
    assert result.model_contract_digest == model.digest() and result.not_reusable is None
    assert (result.training_rows, result.validation_rows, result.audit_rows_reserved) == (
        48,
        16,
        16,
    )
    assert result.prediction_rows == len(rows) == 80
    assert tabular_digest(rows, "regression") == result.prediction_digest
    pipeline = ArtifactStore(root / "artifacts").load_object_trusted(result.artifact_sha256)
    assert isinstance(pipeline, Pipeline)
    estimator = pipeline.named_steps["estimator"]
    assert type(estimator) is catalog.estimator_class("trial-shift", "regression")
    assert getattr(estimator, "center_", None) == 123.5
    replay = score_regression(pipeline, frame, model)
    assert tabular_digest(replay, "regression") == result.prediction_digest
    expected = {
        f"[{i}]": 123.5 + (i - 23.5) / math.sqrt((48**2 - 1) / 12) + shift for i in range(80)
    }
    actual = dict(zip(rows.row_key, rows.prediction, strict=True))
    assert actual == pytest.approx(expected, abs=1e-12, rel=0)
    validation = sum(abs(expected[f"[{i}]"] - (100 + i)) for i in range(48, 64)) / 16
    assert result.candidate is not None and result.candidate.metric == "mae"
    assert result.candidate.expected_rows == result.candidate.predicted_rows == 16
    assert result.candidate.score == pytest.approx(validation, abs=1e-12, rel=0)


def exercise(root: Path, mode: str) -> dict[str, str]:
    """Reconcile the run, recover across restarts and refuse stale evidence."""
    if root.name != "workspace" or Path(sys.prefix).resolve().parents[1] != root.parent:
        raise ValueError("Run only from the disposable wheel test environment")
    admit(mode)
    spec, frame = panel()
    offset = 9 if mode == "config" else 5
    payload = public_model(spec, "ridge").model_dump(mode="json")
    payload["algorithm"].update(
        algorithm_id=EXPECTED.algorithm_id,
        implementation_version="1.0",
        parameters={"offset": offset},
    )
    model = ModelContract.model_validate_json(json.dumps(payload))
    snapshot = root / "fixture.txt"
    if mode == "fit":
        check_aliases(spec, frame)
        sources = freeze_public(
            root, spec, frame, {"fixture": "wheel"}, datetime(2026, 1, 1, tzinfo=UTC)
        )
        snapshot.write_text(sources["csv_snapshot"])
    policy = public_policy(model, min_events=10)

    def run(key: str) -> TabularRunResult:
        return run_tabular(root, model, snapshot.read_text(), key, policy)

    journal = RunJournal(root / "control.sqlite")
    store = TabularStore(root / "analytics.duckdb", "regression")
    key = "original" if mode in ("fit", "replay") else mode
    if key != "original":
        with pytest.raises(ValueError, match="already binds"):
            run("original")
        assert journal.status("original")["attempts"] == 1
        assert journal.status("original")["state"] == "succeeded"
    if mode == "incompatible":
        with pytest.raises(ValueError, match="implementation version"):
            model_registry.make_model(model.algorithm, spec)
        with pytest.raises(ValueError, match="implementation version"):
            run(key)
        assert journal.status(key)["state"] == "failed" and journal.status(key)["attempts"] == 1
        assert store.read(model.model_id, model.model_version, key).empty
        return {"version": "refused"}
    result = run(key)
    assert journal.status(key)["attempts"] == journal.status("original")["attempts"] == 1
    receipt = root / "original.json"
    if mode == "fit":
        receipt.write_text(result.model_dump_json())
    if mode == "replay":
        assert result == TabularRunResult.model_validate_json(receipt.read_bytes())
    identity = (result.model_id, result.model_version)
    rows = store.read(*identity, key)
    delta = {"module": 1, "runtime": 2, "helper": 3}.get(mode, 0)
    verify_rows(root, result, model, frame, rows, offset + delta)
    assert result.candidate is not None
    if mode == "config":
        old = store.read(*identity, "original")
        assert tabular_digest(old, "regression") != result.prediction_digest
        store.write(*identity, key, old, replace=True)
        with pytest.raises(ValueError, match="no longer matches evidence"):
            run(key)
        store.write(*identity, key, rows, replace=True)
        assert run(key) == result and journal.status(key)["attempts"] == 1
    return {
        "panel": result.candidate.panel_digest,
        "runtime": result.runtime_digest,
        "model": result.model_contract_digest,
        "class": catalog.registered_fingerprint("trial-shift", "regression"),
        "predictions": result.prediction_digest,
    }


if __name__ == "__main__":
    print(json.dumps(exercise(Path.cwd(), sys.argv[1])))
