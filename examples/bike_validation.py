"""Replay the frozen bike comparison on one validation window, entirely offline."""

import io
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median
from typing import Any

import joblib
import pandas as pd
from ml_contracts import ModelContract
from ml_delivery.public_data import bike_frame
from ml_framework.data import keys
from ml_framework.tabular import fit_regression, score_regression

from examples import public_inputs

MODELS = Path(__file__).resolve().parents[1] / "models/bike"
CONTRACTS = {
    "ridge": (
        "ridge.json",
        2952,
        "876f1f7771ab6c94a3702610a445597ffc84ff70e7c57b6abb02d7c613f26d0c",
    ),
    "forest": (
        "random-forest-regressor.json",
        3048,
        "651501c250a78f199b379d25a576978a315522867bfe70ba9ff550d3eeaff616",
    ),
}
SPLIT = (10427, 3476, 3476)


def align(expected: list[str], scored: pd.DataFrame) -> list[float]:
    """Require exactly one score per validation key and return source-clock order."""
    index = scored.row_key
    if not index.is_unique or len(index) != len(expected) or set(index) != set(expected):
        raise ValueError("prediction keys differ from validation")
    pairs = dict(zip(index, scored.prediction, strict=True))
    return [float(pairs[key]) for key in expected]


def errors(predicted: list[float], actual: list[int]) -> dict[str, float]:
    """Count negative predictions and retain them unchanged in both errors."""
    residuals = [p - y for p, y in zip(predicted, actual, strict=True)]
    if not all(map(math.isfinite, residuals)):
        raise ValueError("nonfinite prediction")
    return {
        "mae": fmean(map(abs, residuals)),
        "bias": fmean(residuals),
        "negative_predictions": sum(p < 0 for p in predicted),
    }


def compare(raw: pd.DataFrame, sizes: tuple[int, int, int]) -> dict[str, Any]:
    """Check the fitted estimators against a separate chronological split and both medians."""
    spec, frame = bike_frame(raw)
    frame = frame.sort_values("model_time").reset_index(drop=True)
    if len(frame) != sum(sizes) or min(sizes) < 1:
        raise ValueError("unexpected number of hours")
    start, end = sizes[0], sizes[0] + sizes[1]
    train, valid, reserved = frame.iloc[:start], frame.iloc[start:end], frame.iloc[end:]
    panels = [set(keys(part, spec)) for part in (train, valid, reserved)]
    expected = keys(valid, spec)
    actual = valid.rental_count.tolist()
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for work, hour, count in zip(train.workingday, train.hr, train.rental_count, strict=True):
        groups[work, hour].append(count)
    rule = {pair: median(counts) for pair, counts in groups.items()}
    calendar = [rule[pair] for pair in zip(valid.workingday, valid.hr, strict=True)]
    scores = {
        "median": errors([median(train.rental_count)] * len(valid), actual),
        "calendar": errors(calendar, actual),
    }
    changed = frame.copy()
    changed.loc[end:, "rental_count"] += 1
    split_ids = set()
    for name, (filename, size, digest) in CONTRACTS.items():
        contract = ModelContract.model_validate_json(
            public_inputs.pinned(MODELS / filename, size, digest)
        )
        if contract.dataset != spec:
            raise ValueError("calendar contract changed")
        fits = []
        for source in (frame, changed):
            fit = fit_regression(source, contract)
            split = fit.split
            split_ids.add(split.digest)
            parts = (split.train, split.validation, split.test)
            if [set(keys(part, spec)) for part in parts] != panels or tuple(
                map(len, parts)
            ) != sizes:
                raise ValueError("split differs from the frozen roster")
            scored = score_regression(fit.model, valid.drop(columns="rental_count"), contract)
            predictions = align(expected, scored)
            scores[name] = errors(predictions, actual)
            if not math.isclose(
                scores[name]["mae"], fit.validation_score, abs_tol=1e-10, rel_tol=0
            ) or not math.isclose(
                scores["median"]["mae"], fit.baseline_score, abs_tol=1e-10, rel_tol=0
            ):
                raise ValueError("validation errors differ")
            fits.append((joblib.hash((fit.model, fit.baseline)), predictions))
        if fits[0] != fits[1]:
            raise ValueError("reserved labels affected the fitted result")
    if len(split_ids) != 1:
        raise ValueError("split digests differ")
    return {
        "training_hours": len(train),
        "validation_hours": len(valid),
        "reserved_hours": len(reserved),
        "split": split_ids.pop(),
        "scores": scores,
        "primary_gain": scores["calendar"]["mae"] - scores["ridge"]["mae"],
        "descriptive_only": True,
        "reserved_mutation_invariant": True,
    }


def main() -> int:
    """Print only a fully reconciled replay, withholding output on changed inputs."""
    try:
        payload = public_inputs.hourly()
        controls = public_inputs.bikes(payload)
        report = compare(pd.read_csv(io.BytesIO(payload)), SPLIT)
        result = json.dumps({**controls, **report}, sort_keys=True, allow_nan=False)
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError, RuntimeError):
        print("Bike replay stopped. Check the pinned file, contracts and split.", file=sys.stderr)
        return 2
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
