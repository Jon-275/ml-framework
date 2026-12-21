"""Strict external JSON loading and schema resources."""

from __future__ import annotations

import json
from importlib.resources import files

from pydantic import JsonValue

from .analysis import AnalysisRecord
from .base import ContractBase
from .data import DatasetSpec, DataSnapshotRef
from .errors import ErrorEnvelope
from .features import FeatureSchema
from .forecast_evidence import ForecastEvaluationRecord
from .history import HistoryRecipe
from .intake import DecisionSpec, FieldMapping, OperationsSpec, OutputSpec
from .manifest import SnapshotManifest
from .model import ForecastSpec, ModelContract
from .prediction import PredictionRecord
from .promotion import EvaluationRecord, PromotionDecision, PromotionPolicy
from .simulation import SimulationInputs
from .workflow import WorkflowSpec

CONTRACT_TYPES: dict[str, type[ContractBase]] = {
    "analysis": AnalysisRecord,
    "workflow": WorkflowSpec,
    "decision-spec": DecisionSpec,
    "field-mapping": FieldMapping,
    "operations-spec": OperationsSpec,
    "output-spec": OutputSpec,
    "model": ModelContract,
    "dataset": DatasetSpec,
    "forecast": ForecastSpec,
    "simulation": SimulationInputs,
    "snapshot": DataSnapshotRef,
    "snapshot-manifest": SnapshotManifest,
    "policy": PromotionPolicy,
    "evaluation": EvaluationRecord,
    "decision": PromotionDecision,
    "forecast-evaluation": ForecastEvaluationRecord,
    "feature-schema": FeatureSchema,
    "history-recipe": HistoryRecipe,
    "prediction": PredictionRecord,
    "error": ErrorEnvelope,
}


def _unique_object(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _reject_constant(token: str) -> None:
    raise ValueError("nonfinite JSON constant")


def load_contract(kind: str, payload: str | bytes) -> ContractBase:
    """Reject ambiguous JSON before type and semantic validation.

    JSON accepts ISO timestamps and arrays; strict Python constructors require
    aware datetime objects and tuples. This does not verify artifact bytes.
    """
    if kind not in CONTRACT_TYPES:
        raise ValueError("unknown contract kind")
    try:
        value = json.loads(
            payload, object_pairs_hook=_unique_object, parse_constant=_reject_constant
        )
        return CONTRACT_TYPES[kind].model_validate_json(json.dumps(value, allow_nan=False))
    except (ValueError, RecursionError, OverflowError):
        if kind not in {"snapshot-manifest", "simulation"}:
            raise
    # Extra field names and decoder errors can include private source values.
    if kind == "simulation":
        raise ValueError("invalid simulation inputs, check source, paths and periods")
    raise ValueError("invalid snapshot manifest")


def schema_document(name: str, version: str | None = None) -> str:
    """The packaged JSON schema of contract ``name``: its current version, or ``version``.

    Earlier versions stay packaged, so documents written under them can still
    be validated (``policy`` 0.1.0, for example).

    Raises:
        ValueError: ``name`` is not a contract kind, or ``version`` of it was
            never published.
    """
    if name not in CONTRACT_TYPES:
        raise ValueError("unknown contract kind")
    chosen = version or CONTRACT_TYPES[name].CURRENT_SCHEMA_VERSION
    resource = files("ml_contracts").joinpath("schemas", f"{name}-{chosen}.json")
    if not resource.is_file():
        raise ValueError(f"no published {name} schema version {chosen}")
    return resource.read_text("utf-8")
