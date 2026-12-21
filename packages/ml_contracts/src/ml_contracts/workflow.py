"""Portable analyst inputs. No execution authority, storage or provider imports."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Annotated, ClassVar, Literal, Protocol, Self

from pydantic import (
    AwareDatetime,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationInfo,
    model_validator,
)

from .base import ColumnName, ContractBase, Digest, Identifier, PositiveInt, SafeValueError

type Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$")]
type Text = Annotated[str, Field(min_length=1, max_length=512, pattern=r"^[^\x00-\x1f`$}{]+$")]
type Fraction = Annotated[float, Field(gt=0, lt=1)]
type Seed = Annotated[int, Field(ge=0, le=4294967295)]


def _integer(value: object) -> int:
    """Forbid equal-valued booleans and floats in literal integer fields."""
    if type(value) is not int:
        raise SafeValueError("use an integer")
    return value


def _boolean(value: object) -> bool:
    """Reject numeric equivalents of literal booleans."""
    if not isinstance(value, bool):
        raise SafeValueError("use a boolean")
    return value


_UTC_PATTERN = (
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]{1,6})?(?:Z|\+00:00)$"
)


def _instant(value: object, info: ValidationInfo) -> datetime:
    """Check precision before parsing can truncate a cutoff or interpret an epoch."""
    if info.mode == "json" and isinstance(value, str) and re.fullmatch(_UTC_PATTERN, value):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            raise SafeValueError("use a valid UTC timestamp") from None
    if type(value) is datetime and value.utcoffset() == timedelta(0):
        return value
    raise SafeValueError("use a UTC timestamp with seconds and at most six fractional digits")


type Instant = Annotated[
    AwareDatetime,
    BeforeValidator(_instant),
    Field(json_schema_extra={"pattern": _UTC_PATTERN}),
]


class Purpose(ContractBase):
    """Decision and supplied interpretation of the target."""

    decision: Identifier
    question: Text
    population: Text
    observation: Text
    outcome: Text
    horizon_hours: Annotated[int, Field(ge=0)]
    intended_use: Text
    excluded_uses: Annotated[tuple[Text, ...], Field(min_length=1)]
    owner: Identifier
    reviewer: Identifier
    success: Text


class InputField(ContractBase):
    """One physical binding, including the clock for point-in-time availability."""

    source: ColumnName
    column: ColumnName
    role: Literal["key", "entity", "time", "feature", "target", "candidate", "reference"]
    dtype: Literal["string", "integer", "float", "datetime"]
    unit: Name
    available_at: ColumnName
    nullable: Annotated[Literal[False], BeforeValidator(_boolean)]


class Total(ContractBase):
    """A control sum in the field's own unit."""

    column: ColumnName
    expected: Annotated[str, Field(pattern=r"^-?[0-9]+(\.[0-9]+)?$")]


class InputSpec(ContractBase):
    """Approved relative source alias and a complete, unique field mapping."""

    source: Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,95}\.csv$")]
    format: Literal["csv"]
    dataset: Identifier
    revision: Name
    preparation: Identifier
    timezone: Literal["UTC"]
    cutoff: Instant
    key: Annotated[tuple[ColumnName, ...], Field(min_length=1)]
    entity: ColumnName
    time: ColumnName
    mature_at: ColumnName | None
    target: ColumnName | None
    positive: Annotated[Literal[1], BeforeValidator(_integer)] | None
    expected_rows: PositiveInt
    totals: tuple[Total, ...]
    missing: Literal["reject"]
    exclusions: Literal["purge_unavailable"]
    privacy: Literal["private"]
    fields: tuple[InputField, ...]

    @model_validator(mode="after")
    def mapping(self) -> Self:
        """Keep labels, keys, timestamps, controls and predictive features disjoint."""
        sources = {f.source for f in self.fields}
        roles = {f.column: f.role for f in self.fields}
        if len(sources) != len(self.fields) or len(roles) != len(self.fields):
            raise SafeValueError("use unique physical and canonical column names")
        for role, column in (("target", self.target), ("time", self.time), ("entity", self.entity)):
            if [k for k, v in roles.items() if v == role] != ([column] if column else []):
                raise SafeValueError("match each target, time and entity to its role")
        if len(set(self.key)) != len(self.key) or any(
            roles.get(k) not in ("key", "entity", "time") for k in self.key
        ):
            raise SafeValueError("choose unique key, entity or time columns")
        if bool(self.target) != bool(self.mature_at) or self.mature_at in sources:
            raise SafeValueError("provide a separate maturity clock for a target")
        for f in self.fields:
            if f.role == "time" and (f.dtype != "datetime" or f.unit != "UTC"):
                raise SafeValueError("use a UTC observation clock")
            if f.role in ("entity", "key") and (f.dtype != "string" or f.unit != "id"):
                raise SafeValueError("keep identifiers as text in id units")
            if f.role in ("feature", "candidate", "reference"):
                if f.available_at in sources | {self.mature_at, "after_outcome", "at_origin"}:
                    raise SafeValueError("supply an independent availability column")
            elif f.available_at != ("after_outcome" if f.role == "target" else "at_origin"):
                raise SafeValueError("check field availability against its role")
        numeric = {
            f.column for f in self.fields if f.role == "feature" and f.dtype in ("integer", "float")
        }
        if len({t.column for t in self.totals}) != len(self.totals) or any(
            t.column not in numeric for t in self.totals
        ):
            raise SafeValueError("supply one total per declared numeric feature")
        return self


class Partition(ContractBase):
    """A group or forward development, validation and sealed split."""

    strategy: Literal["temporal", "group"]
    validation_fraction: Fraction
    audit_fraction: Fraction
    gap_hours: Annotated[int, Field(ge=0)]
    group_by: ColumnName
    seed: Seed
    training_window: Literal["expanding", "all_train"]


class Rolling(ContractBase):
    """Non-overlapping origins with a single common reserve."""

    strategy: Literal["rolling"]
    group_by: ColumnName
    gap_hours: Annotated[Literal[0], BeforeValidator(_integer)]
    training_window: Literal["672_hours"]
    frequency: Literal["hourly"]
    horizons: tuple[PositiveInt, ...]
    season: Annotated[int, Field(ge=2)]
    windows: Annotated[int, Field(ge=2)]
    stride: PositiveInt
    reserve_steps: PositiveInt
    seed: Seed


class Panel(ContractBase):
    """Use an already identified panel with no training split."""

    strategy: Literal["supplied", "batch"]


class Logistic(ContractBase):
    """Fixed logistic solver settings."""

    max_iter: Annotated[int, Field(gt=0, le=10000)]
    random_state: Seed


class Forest(ContractBase):
    """Bounded single-thread classifier settings."""

    n_estimators: Annotated[int, Field(gt=0, le=500)]
    random_state: Seed
    n_jobs: Annotated[Literal[1], BeforeValidator(_integer)]


class Ridge(ContractBase):
    """Positive regularization on the original target scale."""

    alpha: Annotated[float, Field(gt=0)]


class Clusters(ContractBase):
    """K-means restarts and cluster count."""

    n_clusters: Annotated[int, Field(ge=2, le=20)]
    n_init: Annotated[int, Field(ge=1, le=20)]
    random_state: Seed


class ETS(ContractBase):
    """Built-in exponential smoothing form."""

    model: Literal["ZZZ", "AAA", "AAN"]


class FitModel(ContractBase):
    """Keep the authored spelling for legacy digests. Resolve through the engine."""

    id: Identifier
    version: Annotated[str, Field(pattern=r"^\d+\.\d+\.\d+$")]
    task: Literal["classification", "regression", "clustering", "forecasting"]
    algorithm: Annotated[str, Field(pattern=r"^[a-z][a-z0-9._-]{0,95}$")]
    provider: Literal["builtin"]
    library: Literal["scikit-learn", "statsforecast"]
    implementation: Annotated[str, Field(pattern=r"^\d+\.\d+\.\d+$")]
    parameters: Logistic | Forest | Ridge | Clusters | ETS
    transform: Literal["standard_numeric_onehot", "none"]


class SavedModel(ContractBase):
    """A pinned fitted run, never a mutable active-model alias."""

    task: Literal["classification", "regression", "clustering", "forecasting"]
    artifact_run: Name


class Pair(ContractBase):
    """Two supplied prediction sources under a common training cutoff."""

    task: Literal["classification", "regression", "clustering", "forecasting"]
    candidate: Name
    reference: Name
    training_end: Instant
    train_entities: Annotated[tuple[Name, ...], Field(min_length=1)]


class Fixed(ContractBase):
    """No search."""

    mode: Literal["fixed"]


class Grid(ContractBase):
    """Candidate regularization values in tie-break order."""

    C: Annotated[tuple[Annotated[float, Field(gt=0)], ...], Field(min_length=1, max_length=100)]


class Search(ContractBase):
    """Declare the complete development selection procedure."""

    mode: Literal["grid"]
    space: Grid
    folds: Annotated[int, Field(ge=2, le=50)]
    strategy: Literal["forward"]
    objective: Literal["roc_auc"]
    aggregation: Literal["equal_fold_mean"]
    blocks: Literal["equal_expanding"]
    seed: Seed
    trials: PositiveInt
    timeout_seconds: PositiveInt
    tie: Literal["first_declared"]
    stop: Literal["complete_or_block"]


class Disabled(ContractBase):
    """No operation requested."""

    mode: Literal["none"]


class Calibration(ContractBase):
    """Exclusive development tail for probability mapping."""

    mode: Literal["isotonic-clip-v1"]
    partition: Literal["development_tail"]
    rows: PositiveInt
    minimum_per_class: PositiveInt


class NoExplanation(ContractBase):
    """No explanation requested."""

    method: Literal["none"]


class Explanation(ContractBase):
    """Held-out aggregate and restricted local explanations."""

    method: Literal["ridge_terms_and_permutation"]
    population: Literal["validation"]
    reference: Literal["training"]
    repeats: PositiveInt
    seed: Seed
    tolerance: Annotated[float, Field(gt=0, le=1e-8)]
    local: Literal["private_only"]


class Monitor(ContractBase):
    """Immutable half-open reference and observation windows."""

    mode: Literal["compare_windows"]
    reference_run: Name
    reference_start: Instant
    reference_end: Instant
    observe_start: Instant
    observe_end: Instant
    as_of: Instant
    input_edges: tuple[float, ...]
    score_edges: tuple[float, ...]
    statistic: Literal["total_variation"]
    alert_above: Fraction
    recover_below: Fraction
    min_units: PositiveInt
    alert: Literal["once_per_episode"]
    score_run: Name

    @model_validator(mode="after")
    def windows(self) -> Self:
        """Prevent leakage, overlapping bins and contradictory alert transitions."""
        if (
            not self.reference_start
            < self.reference_end
            <= self.observe_start
            < self.observe_end
            <= self.as_of
        ):
            raise SafeValueError("choose disjoint ordered windows before review")
        for edges in (self.input_edges, self.score_edges):
            if not edges or tuple(sorted(set(edges))) != edges:
                raise SafeValueError("use strictly increasing bin boundaries")
        if self.recover_below >= self.alert_above:
            raise SafeValueError("recovery must be below the alert level")
        return self


class NoOutcomes(ContractBase):
    """Label-free coverage only."""

    primary: None
    baseline: None


class Evaluation(ContractBase):
    """Evidence and support required before recommending review."""

    policy: Identifier
    baseline: Literal[
        "training_prevalence", "training_median", "two_clusters", "seasonal_naive", "supplied"
    ]
    primary: Literal["roc_auc", "mae", "brier", "silhouette", "mase"]
    direction: Literal["maximize", "minimize"]
    secondary: tuple[
        Literal["average_precision", "roc_auc", "rmse", "bias", "adjusted_rand", "mae"], ...
    ]
    operating_threshold: None
    minimum_improvement: Annotated[float, Field(ge=0)]
    min_rows: PositiveInt
    min_units: Annotated[int, Field(ge=2)]
    min_events: Annotated[int, Field(ge=0)]
    independent_unit: ColumnName
    weight: Literal["row", "series", "entity"]
    alpha: Fraction | None
    bootstrap_resamples: Annotated[int, Field(ge=0, le=100000)]
    uncertainty: Literal["paired_linear_capped", "paired_order", "descriptive"]
    seed: Seed | Literal["evidence_digest"] | None
    slices: tuple[Literal["all"]]
    min_group_units: PositiveInt
    multiplicity: Literal["primary_only"]
    stability_min: Fraction | None = None
    stability_statistic: Literal["min_aligned_agreement"] | None = None
    seeds: tuple[Seed, ...] = ()
    extra_reference: Literal["naive"] | None = None


class Schedule(ContractBase):
    """An inert daily template requiring separate permission to register."""

    timezone: Annotated[str, Field(pattern=r"^[A-Za-z_]+(/[A-Za-z_+-]+)*$")]
    local_time: Annotated[str, Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")]
    frequency: Literal["daily"]
    input_cutoff: Literal["scheduled_instant"]
    missed: Literal["skip_recorded"]


class ExecutionBudget(ContractBase):
    """Job resource limits and transient failure policy."""

    threads: Annotated[Literal[1], BeforeValidator(_integer)] = 1
    concurrency: Annotated[Literal[1], BeforeValidator(_integer)] = 1
    max_seconds: PositiveInt
    memory_mib: PositiveInt
    deterministic: Annotated[Literal[True], BeforeValidator(_boolean)]
    retry_limit: Annotated[int, Field(ge=0)]
    backoff_seconds: PositiveInt
    overlap: Literal["skip_recorded"]
    schedule: Schedule | None = None


class Presentation(ContractBase):
    """Private aggregate output. Raw exports require a different authorization route."""

    audience: Literal["internal"]
    unit: Literal["score", "USD", "kW", "cluster"]
    formats: tuple[Literal["json"], Literal["markdown"]]
    sections: Literal["standard"]
    redaction: Literal["aggregate"]
    min_cell: PositiveInt
    include_row_scores: Annotated[Literal[False], BeforeValidator(_boolean)] = False
    destination: Identifier
    identity: Literal["content"]
    retention_days: PositiveInt
    replay: Literal["verify"]
    logs: Literal["redacted"]
    failure: Literal["preserve"]


class WorkflowSpec(ContractBase):
    """One versioned design. The engine checks algorithm and provider membership separately."""

    CURRENT_SCHEMA_VERSION: ClassVar[str] = "1"
    model_config = ConfigDict(serialize_by_alias=True)
    schema_version: Literal["workflow/1"] = Field(alias="schema")
    mode: Literal["fit_and_evaluate", "compare", "score", "monitor"]
    purpose: Purpose
    data: InputSpec
    split: Partition | Rolling | Panel
    model: FitModel | SavedModel | Pair
    tuning: Fixed | Search
    calibration: Disabled | Calibration
    explanation: NoExplanation | Explanation
    monitoring: Disabled | Monitor
    evaluation: Evaluation | NoOutcomes
    execution: ExecutionBudget
    output: Presentation

    @model_validator(mode="after")
    def design(self) -> Self:
        """Validate settings across stages without opening a provider or workspace."""
        if self.purpose.owner == self.purpose.reviewer:
            raise SafeValueError("choose an independent reviewer")
        if isinstance(self.monitoring, Monitor) != (self.mode == "monitor"):
            raise SafeValueError("use monitoring settings only for monitoring")
        if (
            isinstance(self.monitoring, Monitor)
            and self.model.task == "classification"
            and any(not 0 < value < 1 for value in self.monitoring.score_edges)
        ):
            raise SafeValueError("use probability boundaries strictly between zero and one")
        if isinstance(self.model, FitModel):
            if self.mode != "fit_and_evaluate" or isinstance(self.split, Panel):
                raise SafeValueError("declare training partitions for fitting")
            self._training(self.model, self.split)
        else:
            if not (
                isinstance(self.tuning, Fixed)
                and isinstance(self.calibration, Disabled)
                and isinstance(self.explanation, NoExplanation)
            ):
                raise SafeValueError("disable fitting options for fixed evidence")
            if isinstance(self.model, Pair):
                if self.model.training_end > self.data.cutoff:
                    raise SafeValueError("end training no later than the data cutoff")
                roles = [f.role for f in self.data.fields]
                if (
                    self.mode != "compare"
                    or self.split.strategy != "supplied"
                    or self.model.candidate == self.model.reference
                    or roles.count("candidate") != 1
                    or roles.count("reference") != 1
                ):
                    raise SafeValueError("provide one candidate and reference for comparison")
            elif self.mode not in ("score", "monitor") or self.split.strategy != "batch":
                raise SafeValueError("use a batch for a saved model")
            elif (
                self.output.unit
                != {
                    "classification": "score",
                    "regression": "USD",
                    "clustering": "cluster",
                    "forecasting": "kW",
                }[self.model.task]
            ):
                raise SafeValueError("match output units to the saved model")
        labelled = self.mode in ("fit_and_evaluate", "compare") and self.model.task != "clustering"
        if bool(self.data.target) != labelled or (self.data.positive is not None) != (
            labelled and self.model.task == "classification"
        ):
            raise SafeValueError("check target and positive class against task")
        for field in self.data.fields:
            if field.role in ("target", "candidate", "reference"):
                expected = (
                    ("integer", "binary")
                    if self.model.task == "classification"
                    else ("float", self.output.unit)
                )
                if field.role != "target" and self.model.task == "classification":
                    expected = ("float", "score")
                elif self.model.task == "clustering":
                    expected = ("string", "cluster")
                if (field.dtype, field.unit) != expected:
                    raise SafeValueError("align outcome type and unit to task")
        if self.mode != "compare" and any(
            f.role in ("candidate", "reference") for f in self.data.fields
        ):
            raise SafeValueError("remove supplied predictions from model inputs")
        if isinstance(self.evaluation, Evaluation):
            if self.mode in ("score", "monitor"):
                raise SafeValueError("omit outcome statistics on a batch")
            self._evidence(self.evaluation)
        elif self.mode not in ("score", "monitor"):
            raise SafeValueError("supply an evaluation policy")
        return self

    def _training(self, model: FitModel, split: Partition | Rolling) -> None:
        """Bind parameters, transform and split to a single training family."""
        params = model.parameters
        task = (
            "classification"
            if isinstance(params, (Logistic, Forest))
            else "regression"
            if isinstance(params, Ridge)
            else "clustering"
            if isinstance(params, Clusters)
            else "forecasting"
        )
        forecast = task == "forecasting"
        if (
            task != model.task
            or (model.library == "statsforecast") != forecast
            or (model.transform == "none") != forecast
            or split.group_by != self.data.entity
            or any(f.role == "feature" for f in self.data.fields) == forecast
        ):
            raise SafeValueError("check task, parameters, transform and grouping")
        if isinstance(split, Partition):
            if (
                forecast
                or split.validation_fraction + split.audit_fraction >= 1
                or (split.strategy == "temporal") != (split.training_window == "expanding")
            ):
                raise SafeValueError("leave a training partition with a compatible window")
        elif (
            not forecast
            or not split.horizons
            or tuple(sorted(set(split.horizons))) != split.horizons
            or split.horizons[-1] != self.purpose.horizon_hours
            or split.stride < split.horizons[-1]
            or split.reserve_steps < split.horizons[-1]
        ):
            raise SafeValueError("supply increasing horizons and non-overlapping origins")
        if isinstance(self.tuning, Search):
            grid = self.tuning.space.C
            if (
                not isinstance(params, Logistic)
                or split.strategy != "temporal"
                or len(set(grid)) != len(grid)
                or self.tuning.trials != len(grid)
                or isinstance(self.calibration, Calibration)
            ):
                raise SafeValueError("use one complete forward logistic search")
        if isinstance(self.calibration, Calibration):
            if (
                task != "classification"
                or not isinstance(split, Partition)
                or self.calibration.rows < 2 * self.calibration.minimum_per_class
            ):
                raise SafeValueError("reserve enough classification examples for calibration")
            # Check the declared fractions without a floating-point rounding surplus.
            development = (
                1 - Decimal(str(split.validation_fraction)) - Decimal(str(split.audit_fraction))
            )
            if self.calibration.rows >= self.data.expected_rows * development:
                raise SafeValueError("leave training rows after reserving calibration data")
        if isinstance(self.explanation, Explanation) and not isinstance(params, Ridge):
            raise SafeValueError("request terms for ridge only")

    def _supplied_rules(self, rule: Evaluation) -> None:
        """Supplied estimates have their own scales, availability and support rules."""
        task = self.model.task
        expected = {
            "classification": ("brier", "entity", "paired_order", "score", ()),
            "clustering": ("silhouette", "row", "descriptive", "cluster", ("adjusted_rand",)),
            "forecasting": ("mase", "series", "descriptive", "kW", ("mae",)),
        }
        if (
            rule.primary,
            rule.weight,
            rule.uncertainty,
            self.output.unit,
            rule.secondary,
        ) != expected[task] or (
            rule.baseline != "supplied"
            or rule.independent_unit != self.data.entity
            or rule.extra_reference
            or rule.seeds
            or rule.stability_min is not None
            or rule.stability_statistic
            or (rule.direction == "maximize") != (task == "clustering")
            or (task != "classification" and rule.min_events)
            or (self.purpose.horizon_hours == 0) != (task == "clustering")
        ):
            raise SafeValueError("align supplied metrics, units and horizon to the task")
        if rule.uncertainty == "descriptive":
            if rule.alpha is not None or rule.bootstrap_resamples or rule.seed is not None:
                raise SafeValueError("omit draw settings for descriptive comparisons")
        elif (
            rule.alpha != 0.05
            or not isinstance(rule.seed, int)
            or not 500 <= rule.bootstrap_resamples <= 10000
        ):
            raise SafeValueError("use a paired order statistic with an integer seed")

    def _evidence(self, e: Evaluation) -> None:
        """Keep gains, units and uncertainty consistent with the estimand."""
        task = self.model.task
        if task != "classification" and e.min_events:
            raise SafeValueError("event thresholds require a binary outcome")
        profile: tuple[str, str, str, str, str, tuple[str, ...]]
        if self.mode == "compare" and task != "regression":
            self._supplied_rules(e)
            return
        if self.mode == "compare":
            profile = ("mae", "supplied", "entity", "paired_order", "USD", ())
        elif task == "classification":
            profile = (
                "brier" if isinstance(self.calibration, Calibration) else "roc_auc",
                "training_prevalence",
                "row",
                "paired_linear_capped",
                "score",
                ("roc_auc", "average_precision"),
            )
        elif task == "regression":
            profile = (
                "mae",
                "training_median",
                "row",
                "paired_linear_capped",
                "USD",
                ("rmse", "bias"),
            )
        elif task == "clustering":
            profile = (
                "silhouette",
                "two_clusters",
                "row",
                "descriptive",
                "cluster",
                ("adjusted_rand",),
            )
        else:
            profile = (
                "mase",
                "seasonal_naive",
                "series",
                "paired_linear_capped",
                "kW",
                ("mae", "bias"),
            )
        primary, baseline, weight, method, unit, secondary = profile
        if (
            (e.primary, e.baseline, e.weight, e.uncertainty, self.output.unit) != profile[:5]
            or e.independent_unit != self.data.entity
            or (e.direction == "maximize") != (primary in ("roc_auc", "silhouette"))
            or not set(e.secondary) <= set(secondary)
            or e.primary in e.secondary
            or len(set(e.secondary)) != len(e.secondary)
        ):
            raise SafeValueError("align metric, direction, weights and baseline to the task")
        if task == "clustering":
            if (
                len(set(e.seeds)) < 2
                or e.stability_min is None
                or not e.stability_statistic
                or e.alpha is not None
                or e.bootstrap_resamples
                or e.seed is not None
            ):
                raise SafeValueError("provide a descriptive stability rule across distinct seeds")
        elif (
            e.alpha is None
            or not e.bootstrap_resamples
            or (
                not isinstance(e.seed, int)
                if self.mode == "compare"
                else e.seed != "evidence_digest"
            )
            or e.seeds
            or e.stability_min is not None
            or e.stability_statistic
        ):
            raise SafeValueError("use the paired uncertainty procedure for this design")
        if (e.extra_reference is not None) != (task == "forecasting"):
            raise SafeValueError("use a naive reference for forecasting")


class RequestBinding(ContractBase):
    """Durable execution identity. Workspace holds the request namespace."""

    workspace: Identifier
    request_id: Name
    operation: Literal["run", "submit", "schedule", "stop-schedule", "cancel", "retry", "compare"]
    config: Digest
    source: Digest
    snapshot: Digest
    cutoff: Instant
    runtime: Digest
    provider: Digest
    output_scope: Digest
    execution: Digest


class DraftReceipt(ContractBase):
    """A create-only draft write, with a content commitment."""

    alias: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]+\.(yaml|json)$")]
    request_id: Name
    content: Digest


class ApprovedInput(Protocol):
    """An operator-scoped descriptor reader."""

    def read(self, alias: str, scope: Literal["config", "data"]) -> bytes:
        """Return the bounded bytes of an authorized file."""
        ...


class DraftWriter(Protocol):
    """A create-only draft destination."""

    def create(self, alias: str, canonical_bytes: bytes, request_id: str) -> DraftReceipt:
        """Commit and verify a new draft or replay an identical receipt."""
        ...
