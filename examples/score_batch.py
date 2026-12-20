"""Exercise the active scoring client on eight synthetic accounts in a fresh workspace."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from ml_adapters.predictions import PredictionStore
from ml_contracts import DatasetSpec
from ml_delivery.demo import demo_model, demo_policy, synthetic_dataset
from ml_delivery.public_data import freeze_public
from ml_delivery.releases import freeze_reference, promote_run
from ml_delivery.runner import run_experiment
from ml_delivery.serving import score_active, score_with_detail
from ml_framework.data import keys, scoring_spec


def demonstrate(workspace: Path) -> dict[str, object]:
    """Reject reordered features and retry the same batch with the declared projection."""
    spec, frame = synthetic_dataset(300)
    now = datetime(2024, 1, 1, tzinfo=UTC)
    training = freeze_public(workspace, spec, frame, {"case": "history"}, now)["csv_snapshot"]
    model, policy = demo_model(spec), demo_policy(10)
    run_experiment(workspace, model, policy, training, "baseline")
    model = freeze_reference(workspace, model, policy, "baseline")
    run_experiment(workspace, model, policy, training, "train")
    if not promote_run(workspace, model, policy, "train").activated:
        raise RuntimeError("The synthetic model did not qualify. Inspect the comparison.")

    incoming = frame.head(8).drop(columns="renewed").assign(account_id=range(800, 808))
    schema = scoring_spec(model.dataset)

    def freeze(declaration: DatasetSpec, tag: str) -> str:
        """Build a separate immutable snapshot for each schema."""
        return freeze_public(workspace, declaration, incoming, {"case": tag}, now)["csv_snapshot"]

    bad = freeze(
        schema.model_copy(update={"features": tuple(reversed(schema.features))}), "reordered"
    )
    try:
        score_active(workspace, model.model_id, bad, "incoming")
    except ValueError as exc:
        if "scoring snapshot schema" not in str(exc):
            raise
    else:
        raise RuntimeError("Feature drift unexpectedly accepted")

    good = freeze(schema, "corrected")
    receipt = score_with_detail(workspace, model.model_id, good, "incoming")
    batch = receipt.result
    stored = PredictionStore(workspace / "analytics.duckdb").read(
        model.model_id, model.model_version, batch.run_id
    )
    if (
        not receipt.detail
        or sorted(stored.row_key) != sorted(keys(incoming, schema))
        or score_active(workspace, model.model_id, good, "incoming") != batch
    ):
        raise RuntimeError("Hold delivery and check the scoring pin and saved predictions")
    return {
        "refused": True,
        "rows": batch.prediction_rows,
        "digest": batch.prediction_digest,
        "model": model.model_id,
        "snapshot": good,
        "batch": batch.run_id,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-workspace", type=Path)
    workspace = parser.parse_args().new_workspace
    if workspace is None:
        with TemporaryDirectory() as folder:
            print(json.dumps(demonstrate(Path(folder))))
    else:
        workspace.mkdir(parents=True, exist_ok=False)
        print(json.dumps(demonstrate(workspace)))
