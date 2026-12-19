"""Compare source contributions on later calendar hours without fitting their labels."""

from __future__ import annotations

import io
import json
import sys
from collections import Counter
from dataclasses import dataclass
from statistics import fmean
from typing import Any

import numpy as np
import pandas as pd
from ml_contracts import DatasetSpec, ModelContract
from ml_delivery.models import public_model
from ml_delivery.public_data import bike_frame
from ml_framework.diagnostics import Withheld, explain
from ml_framework.tabular import Regressor, make_regressor
from ml_framework.training_steps import fit_features
from numpy.typing import NDArray

from examples import public_inputs

NAMES = (
    "duplicate_prediction",
    "duplicate_original",
    "duplicate_combined",
    "permuted_prediction",
    "permuted_original",
)
type Changes = tuple[float, float, float, float, float]
type Result = Changes | str


@dataclass(frozen=True)
class Fit:
    """One fresh pipeline bound to its own feature order."""

    contract: ModelContract
    model: Regressor


def models(
    spec: DatasetSpec, train: pd.DataFrame, order: NDArray[np.int64]
) -> tuple[Fit, Fit, Fit]:
    """Fit ordinary, perfectly correlated and shuffled training controls."""
    if spec.target is None or sorted(order.tolist()) != list(range(len(train))):
        raise ValueError("invalid training plan")
    payload = spec.model_dump(mode="json")
    field = next(c for c in payload["columns"] if c["name"] == "workingday")
    payload["columns"].append({**field, "name": "duplicate"})
    payload["features"].append("duplicate")
    expanded = DatasetSpec.model_validate_json(json.dumps(payload))
    labels = train[spec.target].to_numpy(copy=True, dtype=float)
    features = train.assign(duplicate=train.workingday)

    def fit(dataset: DatasetSpec, y: NDArray[np.float64]) -> Fit:
        """Apply the same training-only recipe to each variant."""
        contract = public_model(dataset, "ridge")
        model = make_regressor(contract.algorithm, dataset)
        fit_features(features[list(dataset.features)], lambda x: model.fit(x, y))
        return Fit(contract, model)

    return fit(spec, labels.copy()), fit(expanded, labels.copy()), fit(spec, labels[order])


def changes(fits: tuple[Fit, Fit, Fit], row: pd.DataFrame) -> Result:
    """Compare one complete triple or return its first refusal."""
    inputs = row.assign(duplicate=row.workingday)
    results = []
    for fit in fits:
        fields = list(fit.contract.dataset.features)
        answer = explain(fit.contract, fit.model, inputs[fields])
        if isinstance(answer, Withheld):
            return answer.reason
        results.append(answer)
    base, clone, shuffled = results
    term = base.total("workingday")
    other = clone.total("workingday")
    return (
        abs(base.prediction - clone.prediction),
        abs(term - other),
        abs(term - (other + clone.total("duplicate"))),
        abs(base.prediction - shuffled.prediction),
        abs(term - shuffled.total("workingday")),
    )


def summary(rows: list[tuple[str, Result]]) -> dict[str, Any]:
    """Require complete support on at least five dates for a descriptive mean."""
    dates = len({date for date, _ in rows})
    issues = Counter(v for _, v in rows if isinstance(v, str))
    counts = dict(hours=len(rows), dates=dates, withheld=dict(issues))
    if issues or dates < 5:
        return {**counts, "reason": "incomplete" if issues else "low_support"}
    values = [v for _, v in rows if not isinstance(v, str)]
    return {**counts, "means": {name: fmean(v[i] for v in values) for i, name in enumerate(NAMES)}}


def study(raw: pd.DataFrame) -> dict[str, Any]:
    """Use January through June 2011 to explain July noons on the source clock."""
    spec, frame = bike_frame(raw)
    frame = frame.sort_values("model_time")
    time = frame.model_time
    start = pd.Timestamp("2011-07-01", tz="UTC")
    end = pd.Timestamp("2011-08-01", tz="UTC")
    fields = list(spec.features)
    train = frame.loc[time < start, [*fields, "rental_count"]]
    later = frame.loc[
        (time >= start) & (time < end) & (time.dt.hour == 12), ["model_time", *fields]
    ]
    fits = models(spec, train, np.random.default_rng(42).permutation(len(train)))
    groups: dict[str, list[tuple[str, Result]]] = {"all": [], "working": [], "holiday": []}
    for i in range(len(later)):
        hour = later.iloc[[i]]
        item = (hour.model_time.iloc[0].date().isoformat(), changes(fits, hour[fields]))
        groups["all"].append(item)
        for name, field in (("working", "workingday"), ("holiday", "holiday")):
            if hour[field].iloc[0] == "1":
                groups[name].append(item)
    return dict(
        train_hours=len(train),
        unused_hours=len(frame) - len(train) - len(later),
        missing_noons=31 - len(later),
        authorized=False,
        causal_claim=False,
        **{name: summary(rows) for name, rows in groups.items()},
    )


def main() -> int:
    """Check source controls before emitting one aggregate report."""
    try:
        data = public_inputs.hourly()
        public_inputs.bikes(data)
        report = json.dumps(study(pd.read_csv(io.BytesIO(data))), sort_keys=True, allow_nan=False)
    except (ValueError, TypeError, KeyError, RuntimeError, ArithmeticError, OSError):
        print(
            "Explanation study stopped. Check the pinned bike file and study controls.",
            file=sys.stderr,
        )
        return 2
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
