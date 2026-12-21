"""Project a validated renewal design onto the existing decision contracts in memory."""

from ml_contracts import DatasetSpec, ModelContract, PromotionPolicy
from ml_contracts.data import ColumnSpec, SplitSpec
from ml_contracts.intake import (
    ControlTotal,
    DecisionSpec,
    FieldMapping,
    MappedField,
    OperationsSpec,
    OutputSpec,
)
from ml_contracts.model import AlgorithmSpec
from ml_contracts.workflow import (
    Calibration,
    Evaluation,
    FitModel,
    Forest,
    InputSpec,
    Logistic,
    Partition,
    WorkflowSpec,
)
from ml_framework.algorithm_catalog import canonical_id

from .intake import DecisionPackage, checked_decision


def _fields(data: InputSpec, split: Partition, days: int) -> FieldMapping:
    """Bind observation-time features to their physical availability and maturity clocks."""
    if not data.mature_at or split.strategy != "temporal":
        raise ValueError("renewal requires a temporal split and a maturity clock")
    dataset = DatasetSpec(
        dataset_id=data.dataset,
        columns=tuple(
            ColumnSpec(
                name=f.column,
                dtype=f.dtype,
                nullable=f.nullable,
                availability="after_outcome" if f.role == "target" else "at_origin",
            )
            for f in data.fields
        ),
        features=tuple(f.column for f in data.fields if f.role == "feature"),
        target=data.target,
        primary_key=data.key,
        entity_columns=(data.entity,),
        time_column=data.time,
        split=SplitSpec(
            strategy=split.strategy,
            validation_fraction=split.validation_fraction,
            test_fraction=split.audit_fraction,
            seed=split.seed,
            label_horizon=days,
        ),
    )
    return FieldMapping(
        dataset=dataset,
        source_version=data.revision,
        preparation_revision=data.preparation,
        timezone=data.timezone,
        cutoff=data.cutoff,
        horizon_days=days,
        mature_at=data.mature_at,
        fields=tuple(
            MappedField(
                column=f.column,
                source=f.source,
                unit=f.unit,
                available_at=f.available_at if f.role == "feature" else None,
            )
            for f in data.fields
        ),
        expected_rows=data.expected_rows,
        controls=tuple(ControlTotal(column=t.column, expected=t.expected) for t in data.totals),
    )


def _algorithm(model: FitModel) -> AlgorithmSpec:
    """Check built-in classification metadata and retain the caller's algorithm spelling."""
    name = canonical_id(model.algorithm, model.task)
    if not (
        (name == "logistic-regression" and isinstance(model.parameters, Logistic))
        or (name == "random-forest" and isinstance(model.parameters, Forest))
    ):
        raise ValueError("choose matching renewal estimator parameters")
    return AlgorithmSpec(
        algorithm_id=model.algorithm,
        implementation_version=model.implementation,
        task=model.task,
        capabilities=("predict", "predict_proba"),
        parameters=model.parameters.model_dump(mode="json"),
    )


def expand(spec: WorkflowSpec) -> DecisionPackage:
    """Return a fresh renewal draft without reading data or granting execution rights.

    Keep the parent workflow for tuning, calibration, scheduling and evidence settings.
    Reject other task families and durations the day-based contracts cannot express.
    """
    spec = WorkflowSpec.model_validate_json(spec.model_dump_json())
    model, split, evaluation = spec.model, spec.split, spec.evaluation
    if not (
        isinstance(model, FitModel)
        and model.task == "classification"
        and isinstance(split, Partition)
        and isinstance(evaluation, Evaluation)
        and evaluation.primary in ("roc_auc", "brier")
    ):
        raise ValueError("expected a renewal classification design")
    purpose = spec.purpose
    days, remainder = divmod(purpose.horizon_hours, 24)
    if remainder or not days:
        raise ValueError("renewal requires a positive whole-day horizon")
    decision = DecisionSpec(
        decision_id=purpose.decision,
        intended_use=purpose.intended_use,
        prohibited_uses=purpose.excluded_uses,
        users=spec.output.audience,
        population=purpose.population,
        outcome=purpose.outcome,
        horizon_days=days,
        model_ids=(model.id,),
    )
    mapping = _fields(spec.data, split, days)
    draft = ModelContract(
        model_id=model.id,
        model_version=model.version,
        intended_use=decision.intended_use,
        prohibited_uses=decision.prohibited_uses,
        dataset=mapping.dataset,
        promotion_policy_ref=evaluation.policy,
        algorithm=_algorithm(model),
    )
    policy = PromotionPolicy(
        schema_version="0.2.0",
        policy_id=evaluation.policy,
        model_id=model.id,
        task=model.task,
        metric=evaluation.primary,
        calibrated=isinstance(spec.calibration, Calibration),
        direction=evaluation.direction,
        minimum_improvement=evaluation.minimum_improvement,
        minimum_rows=evaluation.min_rows,
        min_events=evaluation.min_events,
        alpha=evaluation.alpha,
        bootstrap_resamples=evaluation.bootstrap_resamples,
    )
    output = OutputSpec(
        primary_key=spec.data.key,
        unit=spec.output.unit,
        destination=spec.output.destination,
    )
    operations = OperationsSpec(model_owner=purpose.owner, reviewer=purpose.reviewer)
    return checked_decision(decision, output, operations, mapping, ((draft, policy),))
