"""Historical compatibility is distinct from permission to activate."""

import hashlib
import json
from pathlib import Path

from ml_adapters.registry import ReleaseReceipt
from ml_delivery.serving import ActiveScoreResult


def test_historical_receipt_and_batch() -> None:
    """A draft used by the old system stays readable as historical evidence."""
    sample = json.loads((Path(__file__).parent / "fixtures/legacy-release.json").read_bytes())
    receipt = ReleaseReceipt.model_validate_json(json.dumps(sample["receipt"]))
    score = ActiveScoreResult.model_validate_json(json.dumps(sample["score"]))
    assert score.active == receipt.active and receipt.activated
    assert receipt.candidate and receipt.candidate.model.lifecycle == "draft"
    assert score.prediction_rows == 1500 and score.active.generation == 1
    assert score.artifact_sha256 == receipt.candidate.artifact_sha256
    base = Path(__file__).parents[1] / "packages/ml_contracts/src/ml_contracts/schemas"
    for name, digest in sample["schemas"].items():
        assert hashlib.sha256((base / name).read_bytes()).hexdigest() == digest, name
