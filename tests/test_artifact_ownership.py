"""Trace a disposable binary run without loading model objects during inspection."""

import hashlib
import importlib.metadata
import json
import shutil
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import duckdb
import joblib
import ml_delivery
import pandas as pd
import pytest
from ml_adapters import SnapshotStore
from ml_adapters.artifacts import ArtifactStore
from ml_adapters.control import RunJournal
from ml_adapters.predictions import PredictionStore
from ml_adapters.registry import ReleaseRegistry
from ml_contracts import ModelContract, PromotionPolicy, canonical_digest
from ml_delivery import demo
from ml_delivery.runner import RunResult, run_experiment, runtime_digest
from ml_framework.data import keys, split_dataset, table_digest
from ml_framework.outputs import prediction_digest

RUN = "trace-demo"


@dataclass(frozen=True)
class Retained:
    """Documents and identities held independently of the inspected copy."""

    model: ModelContract
    policy: PromotionPolicy
    snapshot_id: str
    runtime: str
    receipt: str


def test_trace_after_interruption_and_separate_faults(
    demo_workspace: tuple[Path, dict[str, str]],
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, prepared = demo_workspace
    snapshot = prepared["csv_snapshot"]
    manifest, _ = SnapshotStore(root / "snapshots").load(snapshot)
    model = demo.demo_model(manifest.spec)
    policy = demo.demo_policy(min_events=10)
    runtime = runtime_digest()
    journal = RunJournal(root / "control.sqlite")

    def interrupt(*args: object, **kwargs: object) -> None:
        """Stop before the journal saves the result and inventory."""
        raise RuntimeError("before receipt")

    with monkeypatch.context() as patch:
        patch.setattr(RunJournal, "finish", interrupt)
        with pytest.raises(RuntimeError, match="before receipt"):
            run_experiment(root, model, policy, snapshot, RUN)
    with pytest.raises(ValueError, match="not successfully completed"):
        journal.completed(RUN)
    scores = PredictionStore(root / "analytics.duckdb")
    prior = scores.read(model.model_id, model.model_version, RUN)
    assert len(prior) == 180
    result = run_experiment(root, model, policy, snapshot, RUN)
    assert result.prediction_digest == prediction_digest(prior)
    retained = Retained(model, policy, snapshot, runtime, result.digest())

    def forbid_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("unexpected model load during inspection")

    monkeypatch.setattr(joblib, "load", forbid_load)
    assert run_experiment(root, model, policy, snapshot, RUN) == result
    with pytest.raises(ValueError, match="already binds"):
        run_experiment(root, model, demo.demo_policy(min_events=11), snapshot, RUN)
    assert ReleaseRegistry(root / "control.sqlite").active(model.model_id) is None
    inspect_run(root, retained)
    copies = tmp_path_factory.mktemp("faults")
    for fault in (
        "header",
        "probability",
        "candidate ID",
        "validation score",
        "baseline",
        "binding",
    ):
        copy = shutil.copytree(root, copies / fault)
        damage(copy, result, fault)
        if fault == "baseline":
            with pytest.raises(ValueError, match="artifact bytes"):
                inspect_run(copy, retained)
        else:
            with pytest.raises(AssertionError, match=fault):
                inspect_run(copy, retained)
        inspect_run(root, retained)
    assert RunResult.model_validate_json(journal.completed(RUN)) == result


def inspect_run(root: Path, expected: Retained) -> None:
    database = root / "control.sqlite"
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        binding, attempt, state, raw = db.execute(
            "SELECT binding,attempts,state,result_json FROM runs WHERE run_id=?", (RUN,)
        ).fetchone()
        attempts = db.execute(
            "SELECT attempt,state FROM attempts WHERE run_id=? ORDER BY attempt", (RUN,)
        ).fetchall()
    assert attempts == [(1, "failed"), (2, "succeeded")]
    assert (attempt, state) == (2, "succeeded")
    result = RunResult.model_validate_json(raw)
    model = expected.model
    policy = expected.policy
    assert result.run_id == RUN and result.model_id == model.model_id
    assert result.model_version == model.model_version
    assert result.model_contract_digest == model.digest()
    assert result.runtime_digest == expected.runtime == runtime_digest()
    manifest, frame = SnapshotStore(root / "snapshots").load(expected.snapshot_id)
    assert result.snapshot == manifest.reference
    assert (
        result.snapshot.preparation_revision
        == hashlib.sha256(Path(demo.__file__).read_bytes()).hexdigest()
    )
    assert result.snapshot_manifest_digest == manifest.digest()
    assert (
        result.logical_data_digest == manifest.logical_digest == table_digest(frame, model.dataset)
    )
    assert result.snapshot.dataset_digest == model.dataset.digest() == manifest.spec.digest()
    assert binding == canonical_digest(
        {
            "runtime": expected.runtime,
            "snapshot": manifest.digest(),
            "model": model.digest(),
            "policy": policy.digest(),
        }
    ), "binding"
    split = split_dataset(frame, manifest.spec)
    assert result.split_digest == split.digest
    assert (result.training_rows, result.validation_rows, result.audit_rows_reserved) == (
        108,
        36,
        36,
    )
    panel = canonical_digest(
        {
            "rows": table_digest(split.validation, manifest.spec),
            "split": split.digest,
            "role": "validation",
        }
    )
    decision = result.decision
    assert decision.model_id == model.model_id and decision.policy_digest == policy.digest()
    artifacts = ArtifactStore(root / "artifacts")
    for role, record, digest, reference in (
        ("candidate", result.candidate, result.artifact_sha256, decision.candidate_sha256),
        ("baseline", result.baseline, result.baseline_sha256, decision.reference_sha256),
    ):
        assert (record.run_id, record.model_id) == (RUN, model.model_id), f"{role} ID"
        assert record.policy_digest == policy.digest()
        assert record.metric == policy.metric == "roc_auc" and record.panel_digest == panel
        assert record.expected_rows == record.predicted_rows == len(split.validation)
        assert record.artifact_sha256 == reference == digest
        assert hashlib.sha256(artifacts.verify(digest)).hexdigest() == digest
    rows = read_predictions(root, result)
    assert set(rows.row_key) == set(keys(frame, manifest.spec))
    assert result.prediction_rows == len(rows) == result.snapshot.row_count == 180
    assert prediction_digest(rows) == result.prediction_digest, "probability"
    probabilities = rows.set_index("row_key").probability
    validation = probabilities.loc[keys(split.validation, manifest.spec)].to_list()
    labels = split.validation.renewed.to_list()
    positive = [p for p, y in zip(validation, labels, strict=True) if y == 1]
    negative = [p for p, y in zip(validation, labels, strict=True) if y == 0]
    wins = sum(1 if p > n else 0.5 if p == n else 0 for p in positive for n in negative)
    auc = wins / (len(positive) * len(negative))
    assert result.candidate.score == pytest.approx(auc, abs=1e-12, rel=0), "validation score"
    assert result.baseline.score == 0.5
    assert decision.candidate_evaluation_digest == result.candidate.digest()
    assert decision.reference_evaluation_digest == result.baseline.digest()
    assert result.digest() == expected.receipt


def read_predictions(root: Path, result: RunResult) -> pd.DataFrame:
    database = root / "analytics.duckdb"
    key = (result.model_id, result.model_version, result.run_id)
    with duckdb.connect(str(database), read_only=True) as db:
        header = db.execute(
            "SELECT digest,row_count FROM prediction_sets "
            "WHERE model_id=? AND model_version=? AND run_id=?",
            key,
        ).fetchall()
    assert header == [(result.prediction_digest, result.prediction_rows)], "header"
    return PredictionStore(database).read(*key)


def damage(root: Path, result: RunResult, fault: str) -> None:
    if fault == "baseline":
        (root / "artifacts" / f"{result.baseline_sha256}.joblib").write_bytes(b"changed")
    elif fault in {"probability", "header"}:
        with duckdb.connect(str(root / "analytics.duckdb")) as db:
            if fault == "header":
                db.execute("UPDATE prediction_sets SET row_count=179 WHERE run_id=?", [RUN])
            else:
                db.execute(
                    "UPDATE prediction_rows SET probability=0 WHERE run_id=? AND row_key=?",
                    [RUN, "[0]"],
                )
    else:
        with closing(sqlite3.connect(root / "control.sqlite")) as journal, journal:
            if fault == "binding":
                journal.execute("UPDATE runs SET binding=? WHERE run_id=?", ("0" * 64, RUN))
                return
            payload = json.loads(result.model_dump_json())
            if fault == "candidate ID":
                payload["candidate"]["run_id"] = "different"
            else:
                payload["candidate"]["score"] = 0.1
            journal.execute(
                "UPDATE runs SET result_json=? WHERE run_id=?", (json.dumps(payload), RUN)
            )


def test_runtime_fingerprint_tracks_source_and_installed_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = runtime_digest()
    source = Path(ml_delivery.__file__)
    copied = shutil.copytree(
        source.parent, tmp_path / "delivery", ignore=shutil.ignore_patterns("__pycache__")
    )
    with monkeypatch.context() as patch:
        patch.setattr(ml_delivery, "__file__", str(copied / source.name))
        assert runtime_digest() == original
        with (copied / "demo.py").open("ab") as changed:
            changed.write(b"\n# synthetic revision\n")
        assert runtime_digest() != original

    version = importlib.metadata.version

    def changed_version(name: str) -> str:
        return "synthetic-version" if name == "joblib" else version(name)

    with monkeypatch.context() as patch:
        patch.setattr(importlib.metadata, "version", changed_version)
        assert runtime_digest() != original
    assert runtime_digest() == original
