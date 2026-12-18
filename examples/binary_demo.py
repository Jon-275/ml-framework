"""Run with: uv run --locked python examples/binary_demo.py --workspace work/python-demo"""

from __future__ import annotations

import argparse
from pathlib import Path

from ml_adapters import SnapshotStore
from ml_delivery.demo import demo_model, demo_policy, prepare_demo
from ml_delivery.runner import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    prepared = prepare_demo(args.workspace)
    snapshot_id = prepared["database_snapshot"]
    manifest, _ = SnapshotStore(args.workspace / "snapshots").load(snapshot_id)
    for algorithm in ("logistic-regression", "random-forest"):
        result = run_experiment(
            args.workspace,
            demo_model(manifest.spec, algorithm),
            demo_policy(),
            snapshot_id,
            algorithm + "-python-demo",
        )
        print(
            f"{algorithm}: validation AP={result.candidate.score:.4f}; "
            f"baseline={result.baseline.score:.4f}; "
            f"rows={result.prediction_rows}; decision={result.decision.status}"
        )


if __name__ == "__main__":
    main()
