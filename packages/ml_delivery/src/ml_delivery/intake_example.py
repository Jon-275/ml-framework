"""Create a reproducible local decision package with example data."""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta
from importlib.metadata import version
from pathlib import Path

from ml_contracts import DatasetSpec, ModelContract, PromotionPolicy
from ml_contracts.csv_format import format_csv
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


def init_decision(directory: Path, rows: int = 10) -> None:
    """Create a synthetic renewal draft once. No model code is loaded."""
    if not 10 <= rows <= 10000:
        raise ValueError("choose between 10 and 10000 example rows")
    spec = DatasetSpec(
        dataset_id="renewals",
        columns=(
            ColumnSpec(name="account_id", dtype="string"),
            ColumnSpec(name="observed_at", dtype="datetime"),
            ColumnSpec(name="usage", dtype="integer"),
            ColumnSpec(name="renewed", dtype="integer", availability="after_outcome"),
        ),
        features=("usage",),
        target="renewed",
        primary_key=("account_id",),
        entity_columns=("account_id",),
        time_column="observed_at",
        split=SplitSpec(strategy="temporal", label_horizon=1),
    )
    decision = DecisionSpec(
        decision_id="renewal-review",
        intended_use="Review a synthetic ranking.",
        prohibited_uses=("Customer decisions",),
        users="Analysts",
        population="Synthetic accounts",
        outcome="Renewed by the next day",
        horizon_days=1,
        model_ids=("renewal",),
    )
    model = ModelContract(
        model_id="renewal",
        model_version="0.1.0",
        intended_use=decision.intended_use,
        prohibited_uses=decision.prohibited_uses,
        dataset=spec,
        promotion_policy_ref="ranking",
        algorithm=AlgorithmSpec(
            algorithm_id="sklearn.logistic-regression",
            implementation_version=version("scikit-learn"),
            task="classification",
            capabilities=("predict", "predict_proba"),
            parameters={"max_iter": 300, "random_state": 42},
        ),
    )
    policy = PromotionPolicy(
        schema_version="0.2.0",
        policy_id="ranking",
        model_id="renewal",
        task="classification",
        metric="roc_auc",
        calibrated=False,
        direction="maximize",
        minimum_improvement=0.02,
    )
    output = OutputSpec(primary_key=spec.primary_key, unit="score", destination="local-review")
    start = datetime(1990, 1, 1, tzinfo=UTC)
    rng = random.Random(43)
    examples: list[dict[str, object]] = []
    total = 0
    for i in range(rows):
        observed = start + timedelta(days=i)
        usage = rng.randrange(100)
        total += usage
        examples.append(
            {
                "Account": f"{i + 1:04d}",
                "Date": observed.isoformat(),
                "Sessions": usage,
                "Known": observed.isoformat(),
                "Renewed": int(rng.randrange(100) < usage),
                "Mature": (observed + timedelta(days=1)).isoformat(),
            }
        )
    mapping = FieldMapping(
        dataset=spec,
        source_version="example-v1",
        preparation_revision="synthetic-v1",
        timezone="UTC",
        cutoff=start + timedelta(days=rows),
        horizon_days=1,
        mature_at="Mature",
        fields=(
            MappedField(column="account_id", source="Account", unit="id"),
            MappedField(column="observed_at", source="Date", unit="UTC"),
            MappedField(column="usage", source="Sessions", unit="sessions", available_at="Known"),
            MappedField(column="renewed", source="Renewed", unit="binary"),
        ),
        expected_rows=rows,
        controls=(ControlTotal(column="usage", expected=str(total)),),
    )
    directory.mkdir(parents=True, exist_ok=False)
    for name, contract in (
        ("decision", decision),
        ("operations", OperationsSpec()),
        ("fields", mapping),
        ("output", output),
        ("models/renewal", model),
        ("policies/renewal", policy),
    ):
        path = directory / f"{name}.json"
        path.parent.mkdir(exist_ok=True)
        with path.open("x", encoding="utf-8") as target:
            target.write(contract.model_dump_json(indent=2) + "\n")
    for file in ("example.csv", "errors.csv"):
        if file == "errors.csv":
            examples[1]["Account"] = examples[0]["Account"]
            examples[3]["Known"] = examples[4]["Date"]
        with (directory / file).open("x", encoding="utf-8", newline="") as target:
            target.write(format_csv(tuple(examples[0]), examples, spreadsheet_safe=False))
