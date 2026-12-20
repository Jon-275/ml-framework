"""Local serial train/evaluate/persist workflow. Promotion is eligibility only."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from ml_adapters.artifacts import ArtifactStore
from ml_adapters.control import coordinator_lock, model_job_lock
from ml_adapters.duckdb_store import RunOutputStore
from ml_adapters.predictions import PredictionStore
from ml_adapters.snapshots import SnapshotStore
from ml_contracts import (
    Contract,
    DatasetSpec,
    DataSnapshotRef,
    EvaluationRecord,
    ModelContract,
    PromotionDecision,
    PromotionPolicy,
    assess_candidate,
    canonical_digest,
)
from ml_contracts.base import Digest, Identifier
from ml_framework import algorithm_catalog
from ml_framework.algorithms import probabilities
from ml_framework.data import DatasetSplit, table_digest
from ml_framework.promotion_evidence import entity_keys
from ml_framework.training import fit_binary, score_binary
from pydantic import Field, JsonValue

from .execution import Execution
from .execution import RunIdentity as RunIdentity
from .promotion_evidence import score, tabular_gain

#: Why a run's result must not be reused.
NotReusable = Literal["factory_plugin"]


class RunResult(Contract):
    run_id: Identifier
    model_id: Identifier
    model_version: str
    snapshot: DataSnapshotRef
    snapshot_manifest_digest: Digest
    logical_data_digest: Digest
    model_contract_digest: Digest
    runtime_digest: Digest
    split_digest: Digest
    artifact_sha256: Digest
    baseline_sha256: Digest
    prediction_digest: Digest
    prediction_rows: int
    training_rows: int
    validation_rows: int
    audit_rows_reserved: int
    candidate: EvaluationRecord
    baseline: EvaluationRecord
    decision: PromotionDecision
    #: Why this result must not be reused: ``factory_plugin`` when a registered
    #: ``factory=`` plug-in built the model (see :func:`factory_built`).
    not_reusable: NotReusable | None = None
    usable_resamples: int | None = Field(default=None, ge=0, exclude_if=lambda x: x is None)


#: Factory plug-in runs this process produced: (workspace, run id) -> artifact.
#: Promotion accepts a factory plug-in run's evidence only from this record.
_FRESH_FACTORY_RUNS: dict[tuple[str, str], str] = {}


def factory_built(contract: ModelContract) -> bool:
    """Whether a registered ``factory=`` plug-in builds ``contract``'s model.

    Such a factory is arbitrary code: what it builds may change without any
    change its fingerprint can see (a file or environment variable it reads).
    So its runs are rebuilt on every attempt and never promoted from an
    earlier process's evidence.
    """
    algorithm = contract.algorithm
    found = algorithm_catalog.canonical_id(algorithm.algorithm_id, algorithm.task)
    return found is not None and algorithm_catalog.has_factory(found, algorithm.task)


def promoted(workspace: Path, model_id: str, run_id: str) -> bool:
    """Whether run ``run_id`` of ``model_id`` was compared, under any operation id.

    A compared factory plug-in run is spent, whether it was activated or
    rejected: a decision was committed on its result, so a retry (after a
    worker restart, say) returns that result rather than rebuilding a
    different one under the same run id. A rebuild needs a new run id.
    """
    from ml_adapters.registry import ReleaseRegistry

    database = workspace / "control.sqlite"
    return database.exists() and ReleaseRegistry(database).promoted_run(model_id, run_id)


def record_fresh_factory_run(workspace: Path, run_id: str, artifact_sha256: str) -> None:
    """Note that this process just produced factory plug-in run ``run_id``."""
    _FRESH_FACTORY_RUNS[(str(workspace.resolve()), run_id)] = artifact_sha256


def is_fresh_factory_run(workspace: Path, run_id: str, artifact_sha256: str) -> bool:
    """Whether this process produced factory plug-in run ``run_id`` with that artifact."""
    return _FRESH_FACTORY_RUNS.get((str(workspace.resolve()), run_id)) == artifact_sha256


def _definition(entry: algorithm_catalog.RegisteredEntry) -> JsonValue:
    """What a plug-in entry builds (id, estimators, defaults, distributions, aliases)."""
    algorithm = entry.algorithm
    definition = {
        "id": algorithm.id,
        "estimators": dict(algorithm.estimators),
        "defaults": {task: dict(values) for task, values in algorithm.defaults.items()},
        "distributions": list(algorithm.distributions),
        # Aliases decide which entry a contract's spelling builds.
        "aliases": dict(sorted(algorithm.aliases.items())),
        # A plug-in estimator class may be the user's own code, outside the
        # packages whose source this digest binds: bind what it does.
        "estimator_code": {
            task: entry.fingerprints[task]
            for task in algorithm.tasks
            if task not in algorithm.factories
        },
        # A registered factory builds the model itself: bind what it does,
        # as it was registered.
        "factories": {task: entry.fingerprints[task] for task in algorithm.factories},
    }
    # register() admits only JSON defaults, so this is stable across processes.
    parsed: JsonValue = json.loads(json.dumps(definition, sort_keys=True))
    return parsed


def runtime_digest() -> str:
    """Bind installed library versions and local runtime source bytes, without a Git claim."""
    versions: dict[str, JsonValue] = {
        name: importlib.metadata.version(name)
        for name in (
            "ml-contracts",
            "ml-framework",
            "ml-adapters",
            "ml-delivery",
            "scikit-learn",
            "numpy",
            "pandas",
            "joblib",
            "duckdb",
            "pyarrow",
            "pydantic",
            "pydantic-core",
            "scipy",
            "threadpoolctl",
        )
    }
    # Every library behind a catalog classifier, regressor or clusterer the
    # contract factories build (XGBoost, LightGBM, CatBoost as well as
    # scikit-learn, and any plug-in registered at runtime), so upgrading one
    # invalidates cached runs and old release evidence. A library is recorded
    # under the distribution that provides it (xgboost or xgboost-cpu); one
    # that is not installed is recorded as such.
    # One snapshot of the runtime registry, so a plug-in registered or removed
    # meanwhile is wholly in this digest or wholly out of it.
    registered = algorithm_catalog.runtime_entries()
    for algorithm in (*algorithm_catalog.ALGORITHMS, *(e.algorithm for e in registered)):
        if not set(algorithm.tasks) & set(algorithm_catalog.TABULAR_TASKS):
            continue
        for distribution in algorithm.distributions:
            try:
                versions[distribution] = importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError:
                versions.setdefault(f"{algorithm.library} (not installed)", distribution)
    # A plug-in's definition (estimator class and defaults) is in no source
    # file, so it is bound here: changing it changes the run identity.
    # Sorted by id: the identity does not depend on the order plug-ins registered.
    versions["registered_algorithms"] = [
        _definition(e) for e in sorted(registered, key=lambda e: e.algorithm.id)
    ]
    versions["python"] = sys.version
    sources: dict[str, JsonValue] = {}
    for package in ("ml_contracts", "ml_framework", "ml_adapters", "ml_delivery"):
        module = importlib.import_module(package)
        assert module.__file__ is not None
        root = Path(module.__file__).parent
        for path in sorted(root.rglob("*.py")):
            sources[package + "/" + path.relative_to(root).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    return canonical_digest({"versions": versions, "sources": sources})


def validation_panel(split: DatasetSplit, spec: DatasetSpec) -> str:
    """Bind the same validation population during training and export readback."""
    return canonical_digest(
        {"rows": table_digest(split.validation, spec), "split": split.digest, "role": "validation"}
    )


def _verify_cached_artifacts(store: ArtifactStore, model: str, baseline: str | None) -> None:
    """Check saved bytes before reading predictions. Clustering has no baseline."""
    store.verify(model)
    if baseline is not None:
        store.verify(baseline)


def _cached_rows_match(
    store: RunOutputStore, rows: pd.DataFrame, expected_rows: int, expected_digest: str
) -> bool:
    """Compare count first, then use the same family digest as the original write."""
    return len(rows) == expected_rows and store.digest(rows) == expected_digest


def run_experiment(
    workspace: Path, contract: ModelContract, policy: PromotionPolicy, snapshot_id: str, run_id: str
) -> RunResult:
    """Train or reuse a binary classifier for the bound inputs and return its run record."""
    identity = RunIdentity(run_id=run_id, snapshot_id=snapshot_id)
    contract = contract.submitted_copy()
    policy = PromotionPolicy.model_validate_json(policy.model_dump_json())
    if contract.lifecycle == "paused":
        raise ValueError("paused models cannot run")
    if contract.algorithm.task != "classification":
        raise ValueError("this runner currently implements binary classification only")
    if policy.model_id != contract.model_id or policy.task != "classification":
        raise ValueError("promotion policy does not match model task/identity")
    if (
        contract.promotion_policy_ref is not None
        and contract.promotion_policy_ref != policy.policy_id
    ):
        raise ValueError("model and supplied promotion policy references disagree")
    with model_job_lock(workspace), coordinator_lock(workspace):
        manifest, frame = SnapshotStore(workspace / "snapshots").load(identity.snapshot_id)
        if manifest.spec.digest() != contract.dataset.digest():
            raise ValueError("snapshot dataset contract does not match model")
        runtime = runtime_digest()
        artifacts = ArtifactStore(workspace / "artifacts")
        predictions = PredictionStore(workspace / "analytics.duckdb")
        not_reusable: NotReusable | None = "factory_plugin" if factory_built(contract) else None
        execution = Execution(
            workspace,
            identity,
            {
                "model": contract.digest(),
                "policy": policy.digest(),
                "snapshot": manifest.digest(),
                "runtime": runtime,
            },
            reusable=not_reusable is None
            or promoted(workspace, contract.model_id, identity.run_id),
        )
        start = execution.start
        if start.cached_json is not None:
            cached = RunResult.model_validate_json(start.cached_json)
            _verify_cached_artifacts(artifacts, cached.artifact_sha256, cached.baseline_sha256)
            rows = predictions.read(cached.model_id, cached.model_version, cached.run_id)
            if not _cached_rows_match(
                predictions, rows, cached.prediction_rows, cached.prediction_digest
            ):
                raise ValueError("completed run output no longer matches recorded evidence")
            return cached
        with execution:
            fitted = fit_binary(frame, contract)
            entities = entity_keys(fitted.split.validation, manifest.spec.entity_columns)
            model_digest = artifacts.save(fitted.model)
            baseline_digest = artifacts.save(fitted.baseline)
            # Use the persisted model for batch scoring, verifying the exact saved bytes.
            loaded = artifacts.load_trusted(model_digest)
            scored = score_binary(loaded, frame, contract)
            output_digest = predictions.write(
                contract.model_id,
                contract.model_version,
                identity.run_id,
                scored,
                replace=not_reusable is not None,
            )
            # Bind the same validation panel and split for candidate and frozen baseline.
            panel = validation_panel(fitted.split, manifest.spec)
            time = contract.dataset.time_column
            if time is None:
                trained_through = evaluation_start = evaluation_end = manifest.reference.as_of
            else:
                trained_through = fitted.split.train[time].max().to_pydatetime()
                evaluation_start = fitted.split.validation[time].min().to_pydatetime()
                evaluation_end = fitted.split.validation[time].max().to_pydatetime()
            # Both models are scored with the policy's metric on the validation panel.
            assert contract.dataset.target is not None
            features = fitted.split.validation[list(contract.dataset.features)]
            observed = np.asarray(
                fitted.split.validation[contract.dataset.target], dtype=np.float64
            )
            values = [
                np.asarray(probabilities(model, features), dtype=np.float64)
                for model in (fitted.model, fitted.baseline)
            ]
            candidate_score = score(policy.metric, observed, values[0])
            baseline_score = score(policy.metric, observed, values[1])
            evaluated_at = datetime.now(UTC)
            common = dict(
                schema_version=policy.schema_version,
                model_id=contract.model_id,
                run_id=identity.run_id,
                task="classification",
                policy_digest=policy.digest(),
                panel_digest=panel,
                metric=policy.metric,
                expected_rows=len(fitted.split.validation),
                predicted_rows=len(fitted.split.validation),
                data_checks="passed",
                artifact_checks="passed",
                trained_through=trained_through,
                evaluation_start=evaluation_start,
                evaluation_end=evaluation_end,
                evaluated_at=evaluated_at,
            )
            # JSON validation preserves strict external datetime/array semantics.
            common_json = {
                key: value.isoformat() if isinstance(value, datetime) else value
                for key, value in common.items()
            }
            candidate = EvaluationRecord.model_validate_json(
                json.dumps(
                    {
                        **common_json,
                        "artifact_sha256": model_digest,
                        "score": candidate_score,
                    }
                )
            )
            baseline = EvaluationRecord.model_validate_json(
                json.dumps(
                    {
                        **common_json,
                        "artifact_sha256": baseline_digest,
                        "score": baseline_score,
                    }
                )
            )
            draws: list[int] = []
            gain = (
                tabular_gain(
                    policy,
                    observed,
                    values[0],
                    values[1],
                    {"panel": panel, "candidate": model_digest, "reference": baseline_digest},
                    entities=entities,
                    record_usable=draws.append,
                )
                if policy.schema_version == "0.2.0" and policy.mode == "automatic"
                else None
            )
            decision = assess_candidate(
                policy, candidate, baseline, decided_at=datetime.now(UTC), gain=gain
            )
            result = RunResult(
                run_id=identity.run_id,
                model_id=contract.model_id,
                model_version=contract.model_version,
                snapshot=manifest.reference,
                snapshot_manifest_digest=manifest.digest(),
                logical_data_digest=manifest.logical_digest,
                model_contract_digest=contract.digest(),
                runtime_digest=runtime,
                split_digest=fitted.split.digest,
                artifact_sha256=model_digest,
                baseline_sha256=baseline_digest,
                prediction_digest=output_digest,
                prediction_rows=len(scored),
                training_rows=len(fitted.split.train),
                validation_rows=len(fitted.split.validation),
                audit_rows_reserved=len(fitted.split.test),
                candidate=candidate,
                baseline=baseline,
                decision=decision,
                not_reusable=not_reusable,
                usable_resamples=draws[0] if draws else None,
            )
            execution.finish(result)
            if not_reusable is not None:
                record_fresh_factory_run(workspace, identity.run_id, model_digest)
            return result
