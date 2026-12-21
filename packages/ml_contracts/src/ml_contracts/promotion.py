"""Pure local policy comparison; never activates models or authenticates evidence.

The promotion test (decision D3, 2026-11-17). A schema 0.2.0
:class:`PromotionPolicy` makes a candidate eligible only when all of these hold:

- the evaluation panel has at least ``min_events`` events. Classification
  counts distinct units per class and takes the smaller count, regression
  counts distinct units and forecasts count scored rows;
- the score is a proper metric: ``log_loss`` or ``brier`` for a model whose
  probabilities are calibrated (``calibrated: true``), ``roc_auc``
  otherwise, ``mae`` for a regressor and ``mase`` for a forecaster;
- the gain over the reference is at least ``minimum_improvement`` and is
  shown by a confidence bound, not a point estimate: the one-sided
  ``1 - alpha`` lower bound of a paired bootstrap of the gain
  (:class:`GainEstimate`, computed by the caller on the shared panel) is
  above zero and at least ``minimum_improvement``.

A schema 0.1.0 policy (``minimum_rows`` and a point gain) is still read, with
its bytes and digest unchanged, so stored schedules, runs and receipts stay
readable (a 0.1.0 document is written without the 0.2.0 fields, so it
hashes as before). An automatic 0.1.0 policy is no longer acted on: its comparison is
``blocked`` with reason ``policy_outdated`` until the policy is migrated.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import (
    AwareDatetime,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from .analysis import Decision, Measures, Verdict, direction_for
from .base import (
    Contract,
    ContractBase,
    Digest,
    Identifier,
    NonEmpty,
    PositiveInt,
    SafeValueError,
    Task,
    canonical_digest,
    distinct,
)
from .forecast_evidence import ForecastEvaluationRecord
from .workflow import Evaluation

#: Every metric an evaluation can carry.
Metric = Literal["average_precision", "roc_auc", "log_loss", "brier", "mae", "mase"]
#: The metrics of schema 0.1.0, the only ones a 0.1.0 document may name.
LEGACY_METRICS: frozenset[str] = frozenset({"average_precision", "mae", "mase"})
#: Whether a larger score is better, per metric.
METRIC_DIRECTION: dict[str, Literal["maximize", "minimize"]] = {
    "average_precision": "maximize",
    "roc_auc": "maximize",
    "log_loss": "minimize",
    "brier": "minimize",
    "mae": "minimize",
    "mase": "minimize",
}
#: Fields a 0.1.0 policy does not have; it is serialised without them.
_POLICY_0_2_0_FIELDS = ("min_events", "alpha", "bootstrap_resamples", "calibrated")


def _without(data: Any, fields: tuple[str, ...]) -> Any:
    """``data`` without ``fields``: a 0.1.0 document keeps its exact bytes and digest."""
    if isinstance(data, dict):
        return {key: value for key, value in data.items() if key not in fields}
    return data


#: The safe defaults a 0.2.0 policy gets for the promotion test.
DEFAULT_MIN_EVENTS = 100
DEFAULT_ALPHA = 0.05
DEFAULT_BOOTSTRAP_RESAMPLES = 1_000

SchemaVersion = Literal["0.1.0", "0.2.0"]


class PromotionPolicy(ContractBase):
    """How a candidate model is compared with the incumbent before activation.

    Schema 0.2.0 (written) carries the D3 promotion test: ``min_events``,
    ``alpha``, ``bootstrap_resamples`` and, for a classifier, ``calibrated``;
    a 0.2.0 document that leaves them out gets :data:`DEFAULT_MIN_EVENTS`,
    :data:`DEFAULT_ALPHA` and :data:`DEFAULT_BOOTSTRAP_RESAMPLES`. Schema
    0.1.0 (read only) has none of them; see the module docstring.
    """

    CURRENT_SCHEMA_VERSION: ClassVar[Literal["0.2.0"]] = "0.2.0"
    schema_version: SchemaVersion = "0.1.0"
    kind: Literal["policy"] = "policy"
    policy_id: Identifier
    model_id: Identifier
    task: Task
    mode: Literal["automatic", "disabled"] = "automatic"
    metric: Metric
    direction: Literal["maximize", "minimize"]
    minimum_improvement: Annotated[float, Field(ge=0)] = 0.0
    minimum_rows: PositiveInt = 1
    min_events: PositiveInt | None = None
    alpha: Annotated[float, Field(gt=0, lt=0.5)] | None = None
    bootstrap_resamples: Annotated[int, Field(ge=200, le=100_000)] | None = None
    calibrated: bool | None = None

    @model_serializer(mode="wrap")
    def versioned_fields(self, handler: SerializerFunctionWrapHandler) -> Any:
        """A 0.1.0 policy is written as 0.1.0 wrote it: without the 0.2.0 fields."""
        data = handler(self)
        return _without(data, _POLICY_0_2_0_FIELDS) if self.schema_version == "0.1.0" else data

    @model_validator(mode="before")
    @classmethod
    def promotion_defaults(cls, data: Any) -> Any:
        """A 0.2.0 document gets the safe defaults of the promotion test it leaves out."""
        if isinstance(data, dict) and data.get("schema_version") == "0.2.0":
            data = dict(data)
            data.setdefault("min_events", DEFAULT_MIN_EVENTS)
            data.setdefault("alpha", DEFAULT_ALPHA)
            data.setdefault("bootstrap_resamples", DEFAULT_BOOTSTRAP_RESAMPLES)
        return data

    @model_validator(mode="after")
    def metric_task(self) -> Self:
        """The metric suits the task (and, from 0.2.0, the calibration) and its direction."""
        if self.task == "clustering":
            if self.mode != "disabled":
                raise SafeValueError("clustering automatic selection is not implemented")
            return self
        if self.schema_version == "0.1.0":
            expected = {
                "classification": ("average_precision", "maximize"),
                "regression": ("mae", "minimize"),
                "forecasting": ("mase", "minimize"),
            }
            if (self.metric, self.direction) != expected[self.task]:
                raise SafeValueError("metric and direction must match task")
            if any(
                value is not None
                for value in (
                    self.min_events,
                    self.alpha,
                    self.bootstrap_resamples,
                    self.calibrated,
                )
            ):
                raise SafeValueError(
                    "min_events, alpha, bootstrap_resamples and calibrated need schema 0.2.0"
                )
            return self
        if self.task == "classification":
            if self.calibrated is None:
                raise SafeValueError("a classification policy states whether it is calibrated")
            allowed = ("log_loss", "brier") if self.calibrated else ("roc_auc",)
            if self.metric not in allowed:
                raise SafeValueError(
                    "calibrated probabilities are compared by log_loss or brier, uncalibrated "
                    "scores by roc_auc"
                )
        else:
            if self.calibrated is not None:
                raise SafeValueError("calibrated applies to classification policies only")
            if self.metric != {"regression": "mae", "forecasting": "mase"}[self.task]:
                raise SafeValueError("regression is compared by mae and forecasting by mase")
        if self.direction != METRIC_DIRECTION[self.metric]:
            raise SafeValueError("metric and direction must match task")
        return self


ForecastDependence = Literal["independent", "unknown", "common_shock", "cross_series"]


class ForecastSupportRule(Contract):
    """Immutable opt-in for one model and validation design, before training."""

    kind: Literal["forecast-support"] = "forecast-support"
    policy: PromotionPolicy
    forecast_digest: Digest
    dataset_digest: Digest
    backtest_digest: Digest
    series: Annotated[tuple[NonEmpty, ...], Field(min_length=1)]
    min_series: Annotated[int, Field(ge=2)]
    dependence: ForecastDependence

    @model_validator(mode="after")
    def check(self) -> Self:
        """Only an automatic forecast policy can use the paired review."""
        if (self.policy.task, self.policy.mode, self.policy.schema_version) != (
            "forecasting",
            "automatic",
            "0.2.0",
        ):
            raise ValueError("forecast support requires an automatic forecast policy")
        distinct(self.series, "series")
        if any(s.strip() != s for s in self.series):
            raise ValueError("invalid series ID")
        return self


def _check_score(metric: str, score: float) -> None:
    """Raise unless ``score`` lies in ``metric``'s range."""
    if metric in ("average_precision", "roc_auc", "brier") and not 0 <= score <= 1:
        raise SafeValueError(f"{metric} must be between 0 and 1")
    if metric in ("mae", "mase", "log_loss") and score < 0:
        raise SafeValueError(f"{metric} cannot be negative")


class EvaluationRecord(ContractBase):
    """One model's score on an evaluation panel.

    Schema 0.2.0 adds the D3 metrics (``roc_auc``, ``log_loss``, ``brier``);
    a 0.1.0 record names only ``average_precision`` or ``mae``.
    """

    CURRENT_SCHEMA_VERSION: ClassVar[Literal["0.2.0"]] = "0.2.0"
    schema_version: SchemaVersion = "0.1.0"
    kind: Literal["evaluation"] = "evaluation"
    model_id: Identifier
    run_id: Identifier
    task: Task
    artifact_sha256: Digest
    policy_digest: Digest
    panel_digest: Digest
    metric: Metric
    score: float
    expected_rows: PositiveInt
    predicted_rows: PositiveInt
    data_checks: Literal["passed", "failed"]
    artifact_checks: Literal["passed", "failed"]
    trained_through: AwareDatetime
    evaluation_start: AwareDatetime
    evaluation_end: AwareDatetime
    evaluated_at: AwareDatetime

    @model_validator(mode="after")
    def valid_measurement(self) -> Self:
        """The interval, the timing and the score are coherent."""
        if self.schema_version == "0.1.0" and self.metric not in LEGACY_METRICS:
            raise SafeValueError(f"metric {self.metric} needs evaluation schema 0.2.0")
        if self.evaluation_start > self.evaluation_end:
            raise SafeValueError("evaluation interval is reversed")
        if self.trained_through > self.evaluated_at:
            raise SafeValueError("training cutoff cannot follow evaluation recording time")
        if self.evaluated_at < self.evaluation_end:
            raise SafeValueError("evaluation cannot precede the end of its data")
        if self.task == "forecasting" and self.trained_through >= self.evaluation_start:
            raise SafeValueError("forecast evaluation must follow training cutoff")
        _check_score(self.metric, self.score)
        return self


class GainEstimate(ContractBase):
    """A candidate's gain over its reference on one panel, with its confidence bound.

    ``gain`` is the point estimate, oriented so that positive is better
    (reference score minus candidate score for an error metric).
    ``lower_bound`` is the one-sided ``1 - alpha`` lower confidence bound of
    the gain from ``resamples`` paired bootstrap resamples of ``units``
    (rows, or series for a forecast). ``events`` is what ``min_events`` is
    compared with.
    """

    schema_version: Literal["0.2.0"] = "0.2.0"
    kind: Literal["gain-estimate"] = "gain-estimate"
    metric: Metric
    events: Annotated[int, Field(ge=0)]
    units: PositiveInt
    gain: float
    lower_bound: float
    alpha: Annotated[float, Field(gt=0, lt=0.5)]
    resamples: Annotated[int, Field(ge=200, le=100_000)]

    @model_validator(mode="after")
    def bound_below_estimate(self) -> Self:
        """The lower bound does not exceed the point estimate."""
        if self.lower_bound > self.gain + 1e-12:
            raise SafeValueError("a lower confidence bound cannot exceed the point estimate")
        return self


DecisionReason = Literal[
    "policy_disabled",
    "policy_outdated",
    "incomparable_evidence",
    "failed_checks",
    "insufficient_rows",
    "missing_gain_evidence",
    "insufficient_events",
    "same_artifact",
    "no_improvement",
    "gain_not_significant",
    "improvement_below_threshold",
    "better_candidate",
]
#: Reasons a 0.1.0 decision may give.
_LEGACY_REASONS = frozenset(
    {
        "policy_disabled",
        "incomparable_evidence",
        "failed_checks",
        "insufficient_rows",
        "same_artifact",
        "no_improvement",
        "improvement_below_threshold",
        "better_candidate",
    }
)


class PromotionDecision(ContractBase):
    """The verdict of one comparison; ``gain`` is the 0.2.0 confidence evidence behind it."""

    CURRENT_SCHEMA_VERSION: ClassVar[Literal["0.2.0"]] = "0.2.0"
    schema_version: SchemaVersion = "0.1.0"
    kind: Literal["decision"] = "decision"
    model_id: Identifier
    status: Literal["eligible", "retain", "blocked"]
    reason: DecisionReason
    candidate_sha256: Digest
    reference_sha256: Digest
    candidate_evaluation_digest: Digest
    reference_evaluation_digest: Digest
    policy_digest: Digest
    decided_at: AwareDatetime
    gain: GainEstimate | None = None

    @model_serializer(mode="wrap")
    def versioned_fields(self, handler: SerializerFunctionWrapHandler) -> Any:
        """A 0.1.0 decision is written as 0.1.0 wrote it: without ``gain``."""
        data = handler(self)
        return _without(data, ("gain",)) if self.schema_version == "0.1.0" else data

    @model_validator(mode="after")
    def consistent_verdict(self) -> Self:
        """The status follows from the reason; 0.1.0 has neither gain nor the new reasons."""
        if self.schema_version == "0.1.0" and (
            self.gain is not None or self.reason not in _LEGACY_REASONS
        ):
            raise SafeValueError("gain evidence and its reasons need decision schema 0.2.0")
        expected = {
            "better_candidate": "eligible",
            "same_artifact": "retain",
            "no_improvement": "retain",
            "improvement_below_threshold": "retain",
            "insufficient_events": "retain",
            "gain_not_significant": "retain",
        }.get(self.reason, "blocked")
        if self.status != expected:
            raise SafeValueError("decision status contradicts reason")
        return self


Evidence = EvaluationRecord | ForecastEvaluationRecord


def _incomparable(policy: PromotionPolicy, candidate: Evidence, reference: Evidence) -> bool:
    """Whether the two records do not describe the same policy, panel and forecast cohort."""
    policy_digest = policy.digest()
    if (
        type(candidate) is not type(reference)
        or any(
            record.model_id != policy.model_id
            or record.task != policy.task
            or record.metric != policy.metric
            or record.policy_digest != policy_digest
            for record in (candidate, reference)
        )
        or (
            candidate.panel_digest,
            candidate.expected_rows,
            candidate.evaluation_start,
            candidate.evaluation_end,
        )
        != (
            reference.panel_digest,
            reference.expected_rows,
            reference.evaluation_start,
            reference.evaluation_end,
        )
    ):
        return True
    return (
        isinstance(candidate, ForecastEvaluationRecord)
        and isinstance(reference, ForecastEvaluationRecord)
        and (
            candidate.excluded_zero_scale_series != reference.excluded_zero_scale_series
            or tuple(
                fold.model_dump(exclude={"series", "trained_through", "training_rows"})
                for fold in candidate.folds
            )
            != tuple(
                fold.model_dump(exclude={"series", "trained_through", "training_rows"})
                for fold in reference.folds
            )
            or tuple(
                sorted((item.series_id, item.rows, item.scale) for item in fold.series)
                for fold in candidate.folds
            )
            != tuple(
                sorted((item.series_id, item.rows, item.scale) for item in fold.series)
                for fold in reference.folds
            )
        )
    )


def _meets_policy(policy: PromotionPolicy, gain: GainEstimate) -> bool:
    """Whether ``gain`` was computed at least as strictly as ``policy`` requires."""
    alpha = policy.alpha if policy.alpha is not None else DEFAULT_ALPHA
    resamples = (
        policy.bootstrap_resamples
        if policy.bootstrap_resamples is not None
        else DEFAULT_BOOTSTRAP_RESAMPLES
    )
    return gain.alpha <= alpha and gain.resamples >= resamples


def _point_gain(policy: PromotionPolicy, candidate: Evidence, reference: Evidence) -> float:
    """The candidate's point improvement over the reference (positive is better)."""
    improvement = candidate.score - reference.score
    return -improvement if policy.direction == "minimize" else improvement


def _consistent_support(candidate: Evidence, gain: GainEstimate) -> bool:
    """Check paired support using only counts present in the shared panel."""
    rows = candidate.expected_rows
    if not 2 <= gain.units <= rows:
        return False
    if candidate.task == "classification":
        # A mixed history contributes one unit to each class, using at least two rows.
        return 0 < gain.events <= gain.units and 2 * gain.events <= rows
    if candidate.task == "regression":
        return gain.events == gain.units
    # Rolling forecasts validate the same included cohort at every origin.
    return gain.events == rows and (
        not isinstance(candidate, ForecastEvaluationRecord)
        or gain.units == len(candidate.folds[0].series)
    )


def _consistent_gain(
    policy: PromotionPolicy, candidate: Evidence, reference: Evidence, gain: GainEstimate
) -> bool:
    """Allow rounding from averaging paired losses without moving a decision boundary."""
    point = _point_gain(policy, candidate, reference)
    # Match describe_promotion: subtracting two large means can lose low bits.
    tolerance = 8 * math.ulp(max(candidate.score, reference.score))
    return (
        gain.lower_bound <= gain.gain
        and math.isclose(gain.gain, point, abs_tol=tolerance, rel_tol=1e-12)
        and (gain.gain > 0) == (point > 0)
        and (gain.gain >= policy.minimum_improvement) == (point >= policy.minimum_improvement)
        and _consistent_support(candidate, gain)
    )


def assess_candidate(
    policy: PromotionPolicy,
    candidate: EvaluationRecord | ForecastEvaluationRecord,
    reference: EvaluationRecord | ForecastEvaluationRecord,
    *,
    decided_at: datetime,
    gain: GainEstimate | None = None,
) -> PromotionDecision:
    """Compare caller-supplied facts; eligibility is not actual activation.

    Contradictory paired gains or panel counts block eligibility with
    ``incomparable_evidence``. Delivery must still verify artifact bytes, panel
    lineage and paired estimates independently.

    Args:
        policy: The promotion policy.
        candidate: The candidate's evaluation.
        reference: The incumbent's (or baseline's) evaluation on the same panel.
        decided_at: When the decision is made (not before either evaluation).
        gain: The paired bootstrap gain on the shared panel; a 0.2.0
            automatic policy needs it, computed with at most the policy's
            ``alpha`` and at least its ``bootstrap_resamples``
            (``missing_gain_evidence`` otherwise).

    Raises:
        ValueError: ``decided_at`` is naive or precedes an evaluation, or
            ``gain`` names another metric than the policy.
    """
    # Revalidate even if callers used model_construct or modified nested containers.
    policy = PromotionPolicy.model_validate_json(policy.model_dump_json())
    candidate = type(candidate).model_validate_json(candidate.model_dump_json())
    reference = type(reference).model_validate_json(reference.model_dump_json())
    if gain is not None:
        gain = GainEstimate.model_validate_json(gain.model_dump_json())
        if gain.metric != policy.metric:
            raise SafeValueError("gain evidence is for another metric than the policy")
    policy_digest = policy.digest()
    status: Literal["eligible", "retain", "blocked"] = "blocked"
    reason: DecisionReason
    current = policy.schema_version == "0.2.0"
    if policy.mode == "disabled":
        reason = "policy_disabled"
    elif not current:
        reason = "policy_outdated"
    elif _incomparable(policy, candidate, reference):
        reason = "incomparable_evidence"
    elif any(
        record.data_checks != "passed"
        or record.artifact_checks != "passed"
        or record.predicted_rows != record.expected_rows
        for record in (candidate, reference)
    ):
        reason = "failed_checks"
    elif candidate.expected_rows < policy.minimum_rows:
        reason = "insufficient_rows"
    elif candidate.artifact_sha256 == reference.artifact_sha256:
        status, reason = "retain", "same_artifact"
    elif gain is None or not _meets_policy(policy, gain):
        # Absent, or weaker than the policy asks (a larger alpha, fewer draws).
        reason = "missing_gain_evidence"
    elif not _consistent_gain(policy, candidate, reference, gain):
        reason = "incomparable_evidence"
    elif gain.events < (policy.min_events or DEFAULT_MIN_EVENTS):
        status, reason = "retain", "insufficient_events"
    elif _point_gain(policy, candidate, reference) <= 0:
        status, reason = "retain", "no_improvement"
    elif gain.lower_bound <= 0:
        status, reason = "retain", "gain_not_significant"
    elif gain.lower_bound < policy.minimum_improvement:
        status, reason = "retain", "improvement_below_threshold"
    else:
        status, reason = "eligible", "better_candidate"
    # A caller cannot backdate a decision before the facts it consumes.
    if decided_at.tzinfo is None or decided_at.utcoffset() is None:
        raise SafeValueError("decision timestamp must be timezone-aware")
    if decided_at < max(candidate.evaluated_at, reference.evaluated_at):
        raise SafeValueError("decision cannot precede its evaluations")
    return PromotionDecision(
        schema_version=PromotionDecision.CURRENT_SCHEMA_VERSION,
        model_id=policy.model_id,
        status=status,
        reason=reason,
        candidate_sha256=candidate.artifact_sha256,
        reference_sha256=reference.artifact_sha256,
        candidate_evaluation_digest=candidate.digest(),
        reference_evaluation_digest=reference.digest(),
        policy_digest=policy_digest,
        decided_at=decided_at,
        gain=gain if current else None,
    )


def workflow_seed(panel: str, candidate: str, reference: str) -> int:
    """Pin the draw sequence to the panel and both prediction methods."""
    digest = canonical_digest(
        {"bootstrap": {"panel": panel, "candidate": candidate, "reference": reference}}
    )
    return int(digest[:16], 16)


def _review_blockers(result: Measures, rule: Evaluation, min_cell: int) -> list[str]:
    """Collect all evidence failures before testing an improvement."""
    metric = result.metrics[0]
    support = metric.support
    bounds = metric.uncertainty
    blockers = []
    seed = (
        workflow_seed(result.panel_digest, result.candidate_digest, result.reference_digest)
        if rule.seed == "evidence_digest"
        else rule.seed
    )
    if (
        result.rule_digest != rule.digest()
        or tuple(m.id for m in result.metrics) != (rule.primary, *rule.secondary)
        or metric.direction != rule.direction
        or metric.minimum_gain != rule.minimum_improvement
        or result.candidate_digest == result.reference_digest
        or any(m.source != result.panel_digest or m.support != support for m in result.metrics)
        or support.rows != result.validation
        or (
            rule.primary in ("roc_auc", "brier")
            and support.events is not None
            and (support.events > (support.units or 0) or support.events * 2 > result.validation)
        )
    ):
        blockers.append("Evidence and the frozen comparison rule do not match.")
    if metric.status != "available" or metric.gain is None:
        blockers.append(f"{metric.id} unavailable. {metric.reason}.")
    if support.rows is None or support.rows < rule.min_rows:
        blockers.append(f"At least {rule.min_rows} matched rows are required.")
    if support.units is None or support.units < rule.min_units:
        blockers.append(f"At least {rule.min_units} independent units are required.")
    if support.units is None or support.units < rule.min_group_units or support.groups != 1:
        blockers.append(f"The full group requires {rule.min_group_units} independent units.")
    if rule.min_events and (support.events is None or support.events < rule.min_events):
        blockers.append(f"At least {rule.min_events} distinct units per class are required.")
    if rule.primary == "brier" and not support.events:
        blockers.append("Probability review requires both classes.")
    if rule.primary == "roc_auc" and not support.events:
        blockers.append("Ranking requires both classes.")
    if any(
        v is not None and 0 < v < min_cell for v in (support.units, support.rows, support.events)
    ):
        blockers.append("Support falls below the disclosure minimum.")
    if (
        rule.alpha is None
        or bounds.level != 1 - rule.alpha
        or bounds.attempted != rule.bootstrap_resamples
        or bounds.usable != rule.bootstrap_resamples
        or bounds.lower is None
        or bounds.omitted != 0
        or bounds.upper is not None
        or (
            rule.uncertainty == "paired_linear_capped"
            and metric.gain is not None
            and bounds.lower > metric.gain
        )
        or str(seed) != bounds.seed
    ):
        blockers.append("A complete one-sided paired bound is required.")
    return blockers


def decide(
    measures: Measures | None,
    rule: Evaluation,
    *,
    question: str = "Does the candidate improve on the baseline?",
    owner: str = "Reviewer",
    min_cell: int = 1,
    reference_name: str | None = None,
) -> Decision:
    """Apply workflow review gates to saved evidence. Never change operational state."""
    rule = Evaluation.model_validate(rule)
    if (
        rule.primary not in ("roc_auc", "mae", "brier")
        or rule.direction != direction_for(rule.primary)
        or rule.uncertainty == "descriptive"
        or min_cell < 1
    ):
        raise SafeValueError("unsupported comparison rule")
    ranking = rule.primary == "roc_auc"
    name = "ROC AUC" if ranking else "mean absolute error in USD"
    comparator = "the constant training rate" if ranking else "the supplied operating estimate"
    if rule.baseline == "training_median":
        comparator = "the training median"
    if reference_name is not None:
        comparator = reference_name
    floor = rule.minimum_improvement
    criteria = (
        f"The one-sided lower bound for gain in {name} against {comparator} must be "
        f"positive and at least {floor}. All support checks must pass."
    )
    limitations = (
        "Ranking alone cannot establish calibrated probabilities or the effect of outreach."
        if ranking
        else "Repeated months from one business do not add independent units."
    )
    if rule.baseline == "training_median":
        limitations = "Repeated dates from the same site do not add independent units."
    if rule.primary == "brier":
        name = "Brier score"
        comparator = reference_name or "the constant training rate"
        criteria = (
            f"The one-sided lower bound for reduced Brier loss against {comparator} "
            f"must be positive and at least {floor}. All support checks must pass."
        )
        limitations = "A lower Brier score alone cannot establish calibrated probabilities."
    verdict: Verdict = "unavailable"
    summary = "No paired evidence is available."
    action = "Provide verified paired evidence."
    blockers: list[str] = []
    if measures is not None:
        result = Measures.model_validate(measures)
        blockers = _review_blockers(result, rule, min_cell)
        metric = result.metrics[0]
        bound = metric.uncertainty.lower
        if blockers or bound is None or metric.gain is None:
            verdict = "blocked"
            summary = "Hold the decision. Required evidence is incomplete."
            action = "Review all blockers and collect the missing evidence."
        elif bound <= 0 or bound < floor or metric.gain <= 0 or metric.gain < floor:
            verdict = "retain_baseline"
            failed = min(metric.gain, bound)
            relation = f"{failed} < {floor}" if failed < floor else f"{failed} <= 0"
            summary = f"Keep {comparator}. The gain rule failed ({relation})."
            action = "Keep the current method."
        else:
            verdict = "eligible_for_review"
            summary = f"Eligible for review against {comparator} on {name}."
            action = "Check the sampling assumptions and review the proposed decision rule."
    return Decision(
        question=question,
        owner=owner,
        verdict=verdict,
        summary=summary,
        action=action,
        blockers=tuple(blockers),
        limitations=limitations,
        criteria=criteria,
    )
