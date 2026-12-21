"""Public contract API; no estimators, database drivers or runtime side effects."""

from .base import Contract, SafeValueError, canonical_digest
from .data import (
    ColumnSpec,
    DatasetSpec,
    DataSnapshotRef,
    SplitSpec,
    column_spec_for,
    feature_spec_for,
)
from .errors import ErrorEnvelope
from .features import (
    FeatureIssue,
    FeatureSchema,
    FeatureSpec,
    FeatureValidationError,
    ValidatedFrame,
    normalise_category,
)
from .forecast_evidence import ForecastEvaluationRecord, ForecastFold, SeriesForecastMetric
from .history import HistoryRecipe
from .manifest import Expectations, SnapshotManifest, SourceDeclaration
from .model import AlgorithmSpec, ForecastSpec, ModelContract
from .prediction import PredictionReason, PredictionRecord
from .promotion import (
    EvaluationRecord,
    GainEstimate,
    PromotionDecision,
    PromotionPolicy,
    assess_candidate,
)
from .retraining import LogNotifier, RetrainingConfig, RetrainingNotice, RetrainingNotifier
from .serialization import load_contract, schema_document
from .simulation import SimulationInputs, match_simulation_inputs

__version__ = "1.5.0.dev1"
__all__ = [
    "AlgorithmSpec",
    "ColumnSpec",
    "Contract",
    "DataSnapshotRef",
    "DatasetSpec",
    "ErrorEnvelope",
    "Expectations",
    "FeatureIssue",
    "FeatureSchema",
    "FeatureSpec",
    "FeatureValidationError",
    "LogNotifier",
    "EvaluationRecord",
    "ForecastSpec",
    "GainEstimate",
    "HistoryRecipe",
    "ForecastEvaluationRecord",
    "ForecastFold",
    "SeriesForecastMetric",
    "ModelContract",
    "PredictionReason",
    "PredictionRecord",
    "PromotionDecision",
    "PromotionPolicy",
    "RetrainingConfig",
    "RetrainingNotice",
    "RetrainingNotifier",
    "SafeValueError",
    "SimulationInputs",
    "SnapshotManifest",
    "SourceDeclaration",
    "SplitSpec",
    "ValidatedFrame",
    "assess_candidate",
    "canonical_digest",
    "column_spec_for",
    "feature_spec_for",
    "load_contract",
    "normalise_category",
    "match_simulation_inputs",
    "schema_document",
]
