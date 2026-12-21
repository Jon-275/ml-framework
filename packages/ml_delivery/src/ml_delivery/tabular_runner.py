"""Shared local execution for regression and unlabeled clustering tasks."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

import numpy as np
from ml_adapters.artifacts import ArtifactStore
from ml_adapters.control import coordinator_lock, model_job_lock
from ml_adapters.snapshots import SnapshotStore
from ml_adapters.tabular import TabularStore
from ml_contracts import (
    Contract,
    DataSnapshotRef,
    EvaluationRecord,
    ModelContract,
    PromotionDecision,
    PromotionPolicy,
    assess_candidate,
    canonical_digest,
)
from ml_contracts.base import Digest, Identifier
from ml_contracts.workflow import Clusters, FitModel, Ridge
from ml_framework.algorithm_catalog import Descriptor, resolve_plan
from ml_framework.data import table_digest
from ml_framework.promotion_evidence import entity_keys
from ml_framework.tabular import (
    ClusterDiagnostics,
    Clusterer,
    Regressor,
    fit_clustering,
    fit_regression,
    regression_values,
    score_clustering,
    score_regression,
)
from ml_framework.tabular_outputs import tabular_digest

from .execution import Execution
from .promotion_evidence import tabular_gain
from .runner import (
    NotReusable,
    RunIdentity,
    _cached_rows_match,
    _verify_cached_artifacts,
    factory_built,
    promoted,
    record_fresh_factory_run,
    runtime_digest,
)


class TabularRunResult(Contract):
    kind: Literal["tabular-run"] = "tabular-run"
    task: Literal["regression", "clustering"]
    run_id: Identifier
    model_id: Identifier
    model_version: str
    snapshot: DataSnapshotRef
    snapshot_manifest_digest: Digest
    model_contract_digest: Digest
    runtime_digest: Digest
    split_digest: Digest
    artifact_sha256: Digest
    baseline_sha256: Digest | None
    prediction_digest: Digest
    prediction_rows: int
    training_rows: int
    validation_rows: int
    audit_rows_reserved: int
    candidate: EvaluationRecord | None
    baseline: EvaluationRecord | None
    decision: PromotionDecision | None
    cluster_diagnostics: ClusterDiagnostics | None
    selection_status: Literal["compared", "disabled"]
    #: ``factory_plugin`` when a registered ``factory=`` plug-in built the model:
    #: the run is rebuilt on every attempt (see ``runner.factory_built``).
    not_reusable: NotReusable | None = None


def run_tabular(
    workspace: Path,
    contract: ModelContract,
    snapshot_id: str,
    run_id: str,
    policy: PromotionPolicy | None = None,
) -> TabularRunResult:
    """Fit or reuse a tabular model and return the recorded validation evidence."""
    identity = RunIdentity(run_id=run_id, snapshot_id=snapshot_id)
    contract = contract.submitted_copy()
    task = contract.algorithm.task
    if task not in ("regression", "clustering") or contract.lifecycle == "paused":
        raise ValueError("tabular runner needs an enabled regression or clustering model")
    if policy is not None:
        policy = PromotionPolicy.model_validate_json(policy.model_dump_json())
        if policy.model_id != contract.model_id or policy.task != task:
            raise ValueError("policy does not match model task/identity")
        if contract.promotion_policy_ref not in (None, policy.policy_id):
            raise ValueError("model and supplied policy references disagree")
    if task == "regression" and policy is None:
        raise ValueError("regression comparison requires a policy")
    if task == "clustering" and (
        contract.dataset.target is not None or (policy is not None and policy.mode != "disabled")
    ):
        raise ValueError("clustering requires no labels and automatic selection disabled")
    if task == "clustering" and contract.promotion_policy_ref is not None and policy is None:
        raise ValueError("referenced clustering policy must be supplied")
    with model_job_lock(workspace), coordinator_lock(workspace):
        manifest, frame = SnapshotStore(workspace / "snapshots").load(identity.snapshot_id)
        if manifest.spec.digest() != contract.dataset.digest():
            raise ValueError("snapshot dataset contract does not match model")
        runtime = runtime_digest()
        artifacts = ArtifactStore(workspace / "artifacts")
        store = TabularStore(workspace / "analytics.duckdb", task)
        not_reusable: NotReusable | None = "factory_plugin" if factory_built(contract) else None
        execution = Execution(
            workspace,
            identity,
            {
                "model": contract.digest(),
                "snapshot": manifest.digest(),
                "runtime": runtime,
                "policy": policy.digest() if policy else None,
                "kind": "tabular",
            },
            reusable=not_reusable is None or promoted(workspace, contract.model_id, run_id),
        )
        attempt = execution.start
        if attempt.cached_json is not None:
            previous = TabularRunResult.model_validate_json(attempt.cached_json)
            _verify_cached_artifacts(artifacts, previous.artifact_sha256, previous.baseline_sha256)
            saved = store.read(previous.model_id, previous.model_version, run_id)
            if not _cached_rows_match(
                store, saved, previous.prediction_rows, previous.prediction_digest
            ):
                raise ValueError("completed tabular output no longer matches evidence")
            return previous
        with execution:
            candidate, reference, decision, diagnostics = None, None, None, None
            baseline_digest = None
            if task == "regression":
                assert policy is not None
                regression = fit_regression(frame, contract)
                split = regression.split
                model_digest = artifacts.save_object(regression.model)
                baseline_digest = artifacts.save_object(regression.baseline)
                loaded = cast(Regressor, artifacts.load_object_trusted(model_digest))
                loaded_baseline = cast(Regressor, artifacts.load_object_trusted(baseline_digest))
                scored = score_regression(loaded, frame, contract)
                if tabular_digest(scored, task) != tabular_digest(
                    score_regression(regression.model, frame, contract), task
                ):
                    raise ValueError("reloaded regressor changed predictions")
                validation = split.validation[list(contract.dataset.features)]
                assert contract.dataset.target is not None
                actual = np.asarray(split.validation[contract.dataset.target], dtype=np.float64)
                predicted = [
                    np.asarray(regression_values(model, validation), dtype=np.float64)
                    for model in (loaded, loaded_baseline)
                ]
                scores = [float(np.abs(actual - values).mean()) for values in predicted]
                if not np.allclose(
                    scores,
                    [regression.validation_score, regression.baseline_score],
                    rtol=1e-12,
                    atol=1e-12,
                ):
                    raise ValueError("reloaded regression evidence changed")
                time = contract.dataset.time_column
                common = dict(
                    schema_version=policy.schema_version,
                    model_id=contract.model_id,
                    run_id=run_id,
                    task="regression",
                    policy_digest=policy.digest(),
                    panel_digest=canonical_digest(
                        {
                            "rows": table_digest(split.validation, manifest.spec),
                            "split": split.digest,
                            "role": "validation",
                        }
                    ),
                    metric="mae",
                    expected_rows=len(split.validation),
                    predicted_rows=len(split.validation),
                    data_checks="passed",
                    artifact_checks="passed",
                    trained_through=split.train[time].max().to_pydatetime()
                    if time
                    else manifest.reference.as_of,
                    evaluation_start=split.validation[time].min().to_pydatetime()
                    if time
                    else manifest.reference.as_of,
                    evaluation_end=split.validation[time].max().to_pydatetime()
                    if time
                    else manifest.reference.as_of,
                    evaluated_at=datetime.now(UTC),
                )
                candidate = EvaluationRecord.model_validate(
                    {**common, "artifact_sha256": model_digest, "score": scores[0]}
                )
                reference = EvaluationRecord.model_validate(
                    {**common, "artifact_sha256": baseline_digest, "score": scores[1]}
                )
                gain = (
                    tabular_gain(
                        policy,
                        actual,
                        predicted[0],
                        predicted[1],
                        {
                            "panel": candidate.panel_digest,
                            "candidate": model_digest,
                            "reference": baseline_digest,
                        },
                        entities=entity_keys(split.validation, manifest.spec.entity_columns),
                    )
                    if policy.schema_version == "0.2.0" and policy.mode == "automatic"
                    else None
                )
                decision = assess_candidate(
                    policy, candidate, reference, decided_at=datetime.now(UTC), gain=gain
                )
            else:
                clustering = fit_clustering(frame, contract)
                split = clustering.split
                model_digest = artifacts.save_object(clustering.model)
                cluster_model = cast(Clusterer, artifacts.load_object_trusted(model_digest))
                scored = score_clustering(cluster_model, frame, contract)
                if tabular_digest(scored, task) != tabular_digest(
                    score_clustering(clustering.model, frame, contract), task
                ):
                    raise ValueError("reloaded clusterer changed assignments")
                diagnostics = clustering.diagnostics
            output_digest = store.write(
                contract.model_id,
                contract.model_version,
                run_id,
                scored,
                replace=not_reusable is not None,
            )
            result = TabularRunResult(
                task=task,
                run_id=run_id,
                model_id=contract.model_id,
                model_version=contract.model_version,
                snapshot=manifest.reference,
                snapshot_manifest_digest=manifest.digest(),
                model_contract_digest=contract.digest(),
                runtime_digest=runtime,
                split_digest=split.digest,
                artifact_sha256=model_digest,
                baseline_sha256=baseline_digest,
                prediction_digest=output_digest,
                prediction_rows=len(scored),
                training_rows=len(split.train),
                validation_rows=len(split.validation),
                audit_rows_reserved=len(split.test),
                candidate=candidate,
                baseline=reference,
                decision=decision,
                cluster_diagnostics=diagnostics,
                selection_status="disabled" if task == "clustering" else "compared",
                not_reusable=not_reusable,
            )
            execution.finish(result)
            if not_reusable is not None:
                record_fresh_factory_run(workspace, run_id, result.artifact_sha256)
            return result


def regression_plan(model: FitModel) -> Descriptor:
    """Resolve the fixed Ridge profile without opening a legacy execution."""
    if model.task != "regression" or not isinstance(model.parameters, Ridge):
        raise ValueError("expected a Ridge regression design")
    return resolve_plan(model)


def cluster_plan(model: FitModel) -> Descriptor:
    """Resolve the trainable KMeans profile without legacy storage."""
    if model.task != "clustering" or not isinstance(model.parameters, Clusters):
        raise ValueError("expected a KMeans cluster design")
    return resolve_plan(model)
