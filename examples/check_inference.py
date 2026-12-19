"""Reopen this drill's own tabular candidates in a fresh local interpreter."""

import hashlib
import json
import multiprocessing
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
from ml_adapters.artifacts import ArtifactStore
from ml_contracts import DatasetSpec, ModelContract
from ml_delivery.models import public_model
from ml_delivery.runner import runtime_digest
from ml_framework.tabular import fit_clustering, fit_regression, score_clustering, score_regression
from ml_framework.training import fit_binary, score_binary

_Fit = Callable[[pd.DataFrame, ModelContract], Any]
_Score = Callable[[Any, pd.DataFrame, ModelContract], pd.DataFrame]
_METHODS: dict[str, tuple[_Fit, _Score]] = {
    "logistic-regression": (fit_binary, score_binary),
    "ridge": (fit_regression, score_regression),
    "kmeans": (fit_clustering, score_clustering),
}


def _panel(name: str) -> tuple[ModelContract, pd.DataFrame]:
    """Create three training categories and an ordered 36/12/12 split."""
    i = np.arange(60)
    frame = pd.DataFrame({"id": i, "segment": list("ABC" * 20), "amount": i / 4})
    columns = [
        {"name": "id", "dtype": "integer"},
        {"name": "segment", "dtype": "string"},
        {"name": "amount", "dtype": "float", "nullable": True},
    ]
    if name != "kmeans":
        binary = name == "logistic-regression"
        frame["outcome"] = (i % 5 == 0).astype(int) if binary else (i % 7 + i / 4)
        columns.append(
            {
                "name": "outcome",
                "dtype": "integer" if binary else "float",
                "availability": "after_outcome",
            }
        )
    spec = DatasetSpec.model_validate_json(
        json.dumps(
            {
                "dataset_id": "readback",
                "columns": columns,
                "features": ["segment", "amount"],
                "primary_key": ["id"],
                "target": None if name == "kmeans" else "outcome",
                "split": {"strategy": "ordered"},
            }
        )
    )
    return public_model(spec, name), frame


def _probe() -> pd.DataFrame:
    """Keep all scoring observations outside the original panel."""
    return pd.DataFrame(
        {
            "id": [102, 100, 103, 101],
            "segment": ["Z", "A", "Y", "B"],
            "amount": [4.0, 4.0, 4.0, np.nan],
        }
    )


def train(root: Path, name: str) -> tuple[str, pd.DataFrame]:
    """Return the metadata pin and reference scores to the parent process only."""
    model, frame = _panel(name)
    fit, score = _METHODS[name]
    fitted: Any = fit(frame, model)
    reference = score(fitted.model, _probe(), model)
    metadata = {
        "version": 1,
        "role": "candidate",
        "method": name,
        "model": model.model_dump(mode="json"),
        "runtime": runtime_digest(),
        "source": hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest(),
        "split": fitted.split.digest,
        "artifact": ArtifactStore(root).save_object(fitted.model),
    }
    payload = json.dumps(metadata, sort_keys=True).encode()
    with (root / "bundle.json").open("xb") as output:
        output.write(payload)
    return hashlib.sha256(payload).hexdigest(), reference


def read(root: Path, pin: str) -> pd.DataFrame:
    """Use only the same trusted workspace and the pin retained by train."""
    payload = (root / "bundle.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != pin:
        raise ValueError("metadata differs from training")
    record = json.loads(payload)
    version = record.get("version")
    if type(version) is not int or version != 1 or record.get("role") != "candidate":
        raise ValueError("unsupported metadata")
    if record["runtime"] != runtime_digest():
        raise ValueError("runtime differs from training")
    model = ModelContract.model_validate_json(json.dumps(record["model"]))
    score = _METHODS[record["method"]][1]
    loaded: Any = ArtifactStore(root).load_object_trusted(record["artifact"])
    rows = _probe().iloc[::-1, ::-1]
    for missing in model.dataset.features:
        try:
            score(loaded, rows.drop(columns=missing), model)
        except ValueError as error:
            if str(error) != "input columns do not match dataset contract":
                raise
        else:
            raise ValueError("a missing feature was accepted")
    features = loaded.named_steps["features"]
    encoded = features.transform(rows[list(model.dataset.features)])
    block = encoded[:, -3:]
    values = block.toarray() if hasattr(block, "toarray") else block
    np.testing.assert_array_equal(values, [[0, 1, 0], [0, 0, 0], [1, 0, 0], [0, 0, 0]])
    return score(loaded, rows, model)


def compare(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    """Match identities and discrete results exactly and bound absolute float error."""
    for frame in (actual, expected):
        if not np.isfinite(frame.select_dtypes("number")).all().all():
            raise ValueError("nonfinite score")
    if actual.row_key.tolist() != expected.row_key.tolist():
        raise AssertionError("score keys differ")
    pd.testing.assert_frame_equal(actual, expected, rtol=0, atol=1e-12)


def main() -> None:
    """Create private workspaces and remove them after each independent readback."""
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for name in _METHODS:
            with TemporaryDirectory() as directory:
                root = Path(directory)
                pin, expected = train(root, name)
                actual = pool.submit(read, root, pin).result()
                compare(actual, expected)
                print(f"{name}: {len(actual)} matched")


if __name__ == "__main__":
    main()
