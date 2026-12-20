"""Deterministic synthetic dataset and public-API model composition example."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from ml_adapters import DuckDBSource, FileSource, SnapshotStore, replace_source
from ml_adapters.control import coordinator_lock
from ml_contracts import DatasetSpec, ModelContract, PromotionPolicy
from ml_contracts.promotion import DEFAULT_MIN_EVENTS
from ml_framework import algorithm_catalog, table_digest
from ml_framework.algorithms import published_parameters

#: Rows of the default demo snapshot: enough for the D3 promotion test's safe
#: default of 100 events (143 in its 300-row validation panel).
DEMO_ROWS = 1_500


def synthetic_dataset(rows: int = DEMO_ROWS, seed: int = 7) -> tuple[DatasetSpec, pd.DataFrame]:
    """Build a seeded synthetic renewal table and its matching dataset contract."""
    if isinstance(rows, bool) or not 50 <= rows <= 1_000_000:
        raise ValueError("synthetic rows must be between 50 and 1000000")
    rng = np.random.default_rng(seed)
    usage = np.round(rng.normal(size=rows), 6)
    value = np.round(rng.normal(size=rows), 6)
    segment = rng.choice(["north", "south", "west"], size=rows)
    probability = 1 / (1 + np.exp(-(1.8 * usage - 0.7 * value + (segment == "north") * 0.5)))
    frame = pd.DataFrame(
        {
            "account_id": np.arange(rows, dtype=np.int64),
            "observed_at": pd.date_range("2020-01-01", periods=rows, freq="min", tz="UTC"),
            "usage": usage,
            "value": value,
            "segment": segment,
            "renewed": (rng.random(rows) < probability).astype(np.int64),
        }
    )
    spec = DatasetSpec.model_validate_json(
        json.dumps(
            {
                "dataset_id": "synthetic-renewal",
                "columns": [
                    {"name": "account_id", "dtype": "integer"},
                    {"name": "observed_at", "dtype": "datetime"},
                    {"name": "usage", "dtype": "float"},
                    {"name": "value", "dtype": "float"},
                    {"name": "segment", "dtype": "string"},
                    {"name": "renewed", "dtype": "integer", "availability": "after_outcome"},
                ],
                "features": ["usage", "value", "segment"],
                "target": "renewed",
                "primary_key": ["account_id"],
                "entity_columns": ["account_id"],
                "time_column": "observed_at",
                "split": {"strategy": "random", "seed": 42},
            }
        )
    )
    return spec, frame


def prepare_demo(workspace: Path, rows: int = DEMO_ROWS, seed: int = 7) -> dict[str, str]:
    """Freeze synthetic renewals in the workspace and return the snapshot identifiers."""
    spec, frame = synthetic_dataset(rows, seed)
    with coordinator_lock(workspace):
        data_dir = workspace / "sources"
        data_dir.mkdir(exist_ok=True)
        csv = data_dir / f"synthetic-{rows}-{seed}.csv"
        if csv.exists():
            if table_digest(FileSource(csv).read(spec), spec) != table_digest(frame, spec):
                raise ValueError("existing synthetic CSV does not match requested fixture")
        else:
            frame.to_csv(csv, index=False)
        database = workspace / "analytics.duckdb"
        replace_source(database, "synthetic_accounts", frame, spec)
        snapshots = SnapshotStore(workspace / "snapshots")
        source_version = f"synthetic-v1-{rows}-{seed}"
        preparation = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        as_of = frame["observed_at"].max().to_pydatetime()
        csv_id, db_id = f"{source_version}-csv", f"{source_version}-db"
        first = snapshots.freeze(
            FileSource(csv),
            spec,
            csv_id,
            source_version=source_version,
            preparation_revision=preparation,
            as_of=as_of,
        )
        second = snapshots.freeze(
            DuckDBSource(database, "synthetic_accounts"),
            spec,
            db_id,
            source_version=source_version,
            preparation_revision=preparation,
            as_of=as_of,
        )
        if first.logical_digest != second.logical_digest:
            raise ValueError("file and database snapshots are not logically equivalent")
        return {
            "csv_snapshot": csv_id,
            "database_snapshot": db_id,
            "logical_digest": first.logical_digest,
        }


def demo_model(spec: DatasetSpec, algorithm: str = "logistic-regression") -> ModelContract:
    """The synthetic-renewal demo's model contract for ``algorithm`` (old spellings accepted).

    The contract writes out the parameters the demo has always run with
    (:data:`ml_framework.algorithms.PUBLISHED_PARAMETERS`), so its committed
    contracts in ``models/synthetic-renewal`` and their results reproduce.
    """
    import sklearn

    algorithm_id = algorithm_catalog.resolve(algorithm, "classification")[0].id

    return ModelContract.model_validate_json(
        json.dumps(
            {
                "model_id": "synthetic-renewal",
                "model_version": "0.1.0",
                "lifecycle": "draft",
                "intended_use": "Synthetic reproducible workflow demonstration.",
                "prohibited_uses": ["real_customer_decisions"],
                "dataset": spec.model_dump(mode="json"),
                "algorithm": {
                    "algorithm_id": algorithm_id,
                    "implementation_version": sklearn.__version__,
                    "task": "classification",
                    "capabilities": ["predict", "predict_proba"],
                    # The demo's published parameters, written out (not the catalog's).
                    "parameters": published_parameters(algorithm_id, "classification"),
                },
                "promotion_policy_ref": "synthetic-accuracy-v1",
            }
        )
    )


#: The demo's smallest gain worth an activation, in ROC AUC. On the default
#: 1,500-row snapshot the paired bootstrap of the logistic regression's gain
#: over the baseline (0.3737, lower bound 0.3413 at alpha 0.05) has a
#: standard error of about 0.02 AUC, so a smaller gain is noise.
DEMO_MINIMUM_IMPROVEMENT = 0.02


def demo_policy(min_events: int = DEFAULT_MIN_EVENTS) -> PromotionPolicy:
    """The synthetic demo's D3 promotion policy: uncalibrated scores, compared by ROC AUC.

    It uses the safe default of 100 events: the default 1,500-row snapshot has
    300 validation rows with 143 negatives (the rarer class). A smaller
    snapshot passes a smaller ``min_events`` (tests do).
    """
    return PromotionPolicy(
        schema_version=PromotionPolicy.CURRENT_SCHEMA_VERSION,
        policy_id="synthetic-accuracy-v1",
        model_id="synthetic-renewal",
        task="classification",
        metric="roc_auc",
        direction="maximize",
        calibrated=False,
        min_events=min_events,
        minimum_improvement=DEMO_MINIMUM_IMPROVEMENT,
    )
