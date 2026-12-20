"""A submission keeps its parameters through fitting, interruption and replay."""

import shutil
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import ml_delivery
import pytest
from ml_adapters import SnapshotStore
from ml_adapters.control import RunJournal, saved_run
from ml_adapters.duckdb_store import RunOutputStore
from ml_adapters.forecast_predictions import ForecastStore
from ml_adapters.predictions import PredictionStore
from ml_adapters.run_inventory import AttemptInventory
from ml_adapters.tabular import TabularStore
from ml_contracts import ModelContract, PromotionPolicy, canonical_digest
from ml_delivery import demo, forecast_demo, forecast_runner, runner, tabular_runner
from ml_delivery.execution import Execution
from ml_delivery.models import public_model, public_policy
from ml_delivery.public_data import freeze_public
from ml_framework.forecasting import BacktestPlan
from pydantic import JsonValue

MODELS = Path(__file__).resolve().parents[1] / "models"
# Canonical 1.x JSON hashes calculated directly from the model files at ef80989.
HISTORICAL = {
    "synthetic-renewal/logistic-regression": (
        "374518a6daaa0f316b72a6aa0d61f2047f11cd9360e9c4de94a4d2783bddab82"
    ),
    "bike/ridge": "6792f3f7aefebda405a344b4ef5aa6bb7acc0d7803b752c3c2faaa0242d3b994",
    "profiles/kmeans": "c5ed7a6f7a2e70e9e4f40a217875e35edfb259e2b8666b51d3885ed53c39911e",
    "electricity/mlforecast-random-forest-24h": (
        "780f8c047a37734c804349d60059323e23742b05fc15d25174f92b0240726b8a"
    ),
}
Result = runner.RunResult | tabular_runner.TabularRunResult | forecast_runner.ForecastRunResult


@pytest.mark.parametrize(("path", "digest"), HISTORICAL.items())
def test_saved_model_identity(path: str, digest: str) -> None:
    """Keep every historical model identity even when the runner's source changes."""
    model = ModelContract.model_validate_json((MODELS / f"{path}.json").read_bytes())
    submitted = model.submitted_copy()
    assert submitted.digest() == model.digest() == digest
    model.algorithm.parameters.clear()
    assert submitted.digest() == digest


def _prepare(root: Path, task: str) -> tuple[ModelContract, PromotionPolicy | None, str]:
    """Use a fixed renewal sample, an unlabeled copy or two hourly series."""
    if task == "forecasting":
        snapshot = forecast_demo.prepare_forecast_demo(root, 2, 336)["database_snapshot"]
        spec = SnapshotStore(root / "snapshots").load(snapshot)[0].spec
        model = forecast_demo.forecast_model(spec, "seasonal-naive", windows=2)
        return model, forecast_demo.forecast_policy(), snapshot
    spec, frame = demo.synthetic_dataset(180, seed=7)
    if task == "clustering":
        columns = tuple(c for c in spec.columns if c.name != spec.target)
        spec = spec.model_copy(update={"target": None, "columns": columns})
        frame = frame.drop(columns=["renewed"])
    snapshot = freeze_public(root, spec, frame, {"test": task}, datetime(2021, 1, 1, tzinfo=UTC))[
        "database_snapshot"
    ]
    if task == "classification":
        return demo.demo_model(spec), demo.demo_policy(min_events=10), snapshot
    if task == "clustering":
        return public_model(spec, "kmeans"), None, snapshot
    model = public_model(spec, "ridge")
    return model, public_policy(model, min_events=10), snapshot


def _submit(
    tmp_path: Path,
    contract: ModelContract,
    policy: PromotionPolicy | None,
    snapshot: str,
    key: str,
    plan: BacktestPlan,
) -> Result:
    """Use each runner's public arguments and the same frozen snapshot."""
    task = contract.algorithm.task
    if task == "classification":
        assert policy is not None
        return runner.run_experiment(tmp_path, contract, policy, snapshot, key)
    if task == "forecasting":
        assert policy is not None
        return forecast_runner.run_forecast(tmp_path, contract, policy, snapshot, key, plan)
    return tabular_runner.run_tabular(tmp_path, contract, snapshot, key, policy)


@pytest.mark.parametrize(
    ("task", "fit", "parameter", "initial", "changed"),
    [
        ("classification", "runner.fit_binary", "C", 1, 3),
        ("regression", "tabular_runner.fit_regression", "alpha", 1, 5),
        ("clustering", "tabular_runner.fit_clustering", "n_clusters", 3, 4),
        ("forecasting", "forecast_runner.rolling_backtest", "season_length", 24, 1),
    ],
)
def test_submission_and_retries(
    tmp_path: Path, task: str, fit: str, parameter: str, initial: int, changed: int
) -> None:
    """Exercise a nested edit at fit entry, then interrupt and retry real training."""
    model, policy, snapshot = _prepare(tmp_path, task)
    manifest, _ = SnapshotStore(tmp_path / "snapshots").load(snapshot)
    plan = BacktestPlan(audit_steps=24)
    db = tmp_path / "control.sqlite"
    target = "ml_delivery." + fit
    model.algorithm.parameters[parameter] = initial
    raw = model.model_dump_json()
    original = model.digest()

    def submit(contract: ModelContract, key: str) -> Result:
        """Use each runner's public arguments and the same frozen snapshot."""
        return _submit(tmp_path, contract, policy, snapshot, key, plan)

    # Probe nested JSON at the runner boundary without passing invented options to sklearn.
    probe = ModelContract.model_validate_json(raw)
    probe.algorithm.parameters["nested"] = {"sequence": [1, 2]}
    nested_digest = probe.algorithm.digest()
    with patch(target, side_effect=RuntimeError("stop at fit")) as fitting:
        with pytest.raises(RuntimeError, match="stop at fit"):
            submit(probe, "probe")
    inputs = fitting.call_args.args
    fitted = inputs[3] if task == "forecasting" else inputs[1].algorithm
    nested = probe.algorithm.parameters["nested"]
    assert isinstance(nested, dict) and isinstance(nested["sequence"], list)
    nested["sequence"].append(3)
    nested["changed"] = True
    assert fitted.digest() == nested_digest != probe.algorithm.digest()
    with pytest.raises(ValueError, match="already binds"):
        submit(probe, "probe")

    with patch.object(RunJournal, "finish", side_effect=RuntimeError("before commit")) as finish:
        with pytest.raises(RuntimeError, match="before commit"):
            submit(model, "trial")
    assert RunJournal(db).status("trial")["state"] == "failed"

    interrupted = finish.call_args.args[2]
    assert isinstance(interrupted, Result)
    assert finish.call_args.kwargs["inventory"].result_digest == interrupted.digest()
    model = ModelContract.model_validate_json(raw)
    enter = Execution.__enter__

    def edit_caller(work: Execution) -> Execution:
        """Edit a real estimator parameter after binding but before the retry fits."""
        model.algorithm.parameters[parameter] = changed
        return enter(work)

    with patch.object(Execution, "__enter__", edit_caller):
        result = submit(model, "trial")
    assert result.model_contract_digest == original != model.digest()
    assert result.prediction_digest == interrupted.prediction_digest
    receipt = saved_run(db, "trial")
    assert receipt.attempt == 2
    assert receipt.result_json == result.model_dump_json()

    def inventory_record() -> AttemptInventory:
        """Reconcile every attempt for this run with the committed inventory."""
        with RunJournal(db)._connect() as connection:
            ((number, payload, digest),) = connection.execute(
                "SELECT attempt, payload, digest FROM run_inventories WHERE run_id='trial'"
            ).fetchall()
        record = AttemptInventory.model_validate_json(payload)
        assert record.digest() == digest and record.run_id == receipt.run_id
        assert record.attempt == number == receipt.attempt
        return record

    inventory = inventory_record()
    assert inventory.result_digest == result.digest()
    binding: dict[str, JsonValue] = {
        "model": original,
        "snapshot": manifest.digest(),
        "runtime": result.runtime_digest,
        "policy": policy.digest() if policy else None,
    }
    if task == "forecasting":
        binding.update(kind="forecast", plan=plan.digest())
    elif task != "classification":
        binding["kind"] = "tabular"
    assert inventory.binding == receipt.binding == canonical_digest(binding)

    restored = ModelContract.model_validate_json(raw)
    with patch(target, side_effect=AssertionError("unexpected refit")):
        with pytest.raises(ValueError, match="already binds"):
            submit(model, "trial")
        assert submit(restored, "trial") == result
        source = Path(ml_delivery.__file__)
        clone = shutil.copytree(
            source.parent, tmp_path / "revision", ignore=shutil.ignore_patterns("__pycache__")
        )
        with (clone / "execution.py").open("ab") as changed_source:
            changed_source.write(b"\n# synthetic revision\n")
        with patch.object(ml_delivery, "__file__", str(clone / source.name)):
            runtime = (
                forecast_runner.forecast_runtime_digest
                if task == "forecasting"
                else runner.runtime_digest
            )
            assert runtime() != result.runtime_digest
            with pytest.raises(ValueError, match="already binds"):
                submit(restored, "trial")
        assert submit(restored, "trial") == result
    assert saved_run(db, "trial") == receipt
    assert inventory_record() == inventory
    edited = submit(model, "edited")
    assert edited.model_contract_digest == model.digest()
    assert edited.prediction_digest != result.prediction_digest


@pytest.mark.parametrize("task", ["classification", "regression", "clustering", "forecasting"])
def test_cached_evidence(tmp_path: Path, task: str) -> None:
    """Every replay checks saved artifacts before rows and never repairs a failed read."""
    model, policy, snapshot = _prepare(tmp_path, task)
    plan = BacktestPlan(audit_steps=24)
    db = tmp_path / "control.sqlite"

    if task == "forecasting":
        # Keep the candidate distinct from the default seasonal baseline.
        model.algorithm.parameters["season_length"] = 1

    def submit() -> Result:
        """Replay exactly the same proposal against the saved snapshot."""
        return _submit(tmp_path, model, policy, snapshot, "saved", plan)

    original = submit()
    receipt = saved_run(db, "saved")
    digests: tuple[str, str | None]
    database = tmp_path / "analytics.duckdb"
    store: RunOutputStore
    if isinstance(original, forecast_runner.ForecastRunResult):
        store = ForecastStore(database)
        digests = (original.candidate.artifact_sha256, original.baseline.artifact_sha256)
    else:
        store = (
            PredictionStore(database)
            if isinstance(original, runner.RunResult)
            else TabularStore(database, original.task)
        )
        digests = (original.artifact_sha256, original.baseline_sha256)
    assert (digests[1] is None) == (task == "clustering")
    assert digests[0] != digests[1]

    with patch.object(Execution, "__enter__", side_effect=AssertionError("unexpected refit")):
        assert submit() == original
        for digest in digests:
            if digest is None:
                continue
            artifact = tmp_path / "artifacts" / f"{digest}.joblib"
            payload = artifact.read_bytes()
            artifact.unlink()
            with patch.object(RunOutputStore, "read", side_effect=AssertionError("early read")):
                with pytest.raises(FileNotFoundError) as missing:
                    submit()
                assert missing.value.filename == str(artifact)
                artifact.write_bytes(payload + b"changed")
                with pytest.raises(ValueError, match="artifact bytes"):
                    submit()
            artifact.write_bytes(payload)

        rows = store.read(original.model_id, original.model_version, original.run_id)
        # A truncated result must fail the row-count check before schema validation.
        with (
            patch.object(RunOutputStore, "read", return_value=rows.iloc[:-1, :-1]),
            pytest.raises(ValueError, match="evidence"),
        ):
            submit()
        field = {"classification": "predicted_label", "clustering": "cluster_id"}.get(
            task, "prediction"
        )
        rows.at[0, field] = 1 if rows.at[0, field] == 0 else 0
        with (
            patch.object(RunOutputStore, "read", return_value=rows),
            pytest.raises(ValueError, match="evidence"),
        ):
            submit()
        assert submit().model_dump_json() == receipt.result_json
    assert saved_run(db, "saved") == receipt
