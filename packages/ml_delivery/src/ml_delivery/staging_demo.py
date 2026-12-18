"""Run a synthetic, offline update and recovery exercise from an installed wheel."""

import argparse
import json
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from ml_contracts.base import canonical_digest
from ml_contracts.staging import Evidence, Score, batch_digest

from .staging import Rehearsal


def demo_rows() -> tuple[Score, ...]:
    """Synthetic meter values. The keys intentionally have leading zeros."""
    return tuple(
        Score(key=key, as_of=datetime(2025, 1, 1, tzinfo=UTC), value=value, unit="kW")
        for key, value in (("001", "15.5"), ("002", "18.0"))
    )


def demo_evidence(
    run_id: str, *, model: bytes = b"demo", expires: datetime | None = None
) -> Evidence:
    """Create sample evidence for the recovery drill only."""
    return Evidence(
        tenant="district",
        target="forecast",
        owner="owner",
        purpose="meter-review",
        run_id=run_id,
        source_digest=canonical_digest("synthetic-source"),
        runtime_digest=canonical_digest("synthetic-runtime"),
        model_digest=sha256(model).hexdigest(),
        policy_digest=canonical_digest("synthetic-policy"),
        reference_digest=canonical_digest("synthetic-reference"),
        assessment_digest=canonical_digest(["synthetic", run_id]),
        training_snapshot=canonical_digest("training"),
        scoring_snapshot=canonical_digest("scores"),
        lineage_digest=canonical_digest(["meters", "training", "scores"]),
        rows_digest=batch_digest(demo_rows()),
        eligible=True,
        valid_until=expires or datetime.now(UTC) + timedelta(days=1),
    )


def rehearse(workspace: Path) -> dict[str, str | bool | int | float]:
    """Simulate two deployments, invalidate the second, restore and verify the first."""
    expires = datetime.now(UTC) + timedelta(days=1)
    models = {"first": b"forecast-v1", "second": b"forecast-v2"}

    def resolve(run_id: str) -> Evidence:
        return demo_evidence(run_id, model=models[run_id], expires=expires)

    trial = Rehearsal(
        workspace,
        tenant="district",
        target="forecast",
        reviewer="reviewer",
        operator="ops",
        resolve=resolve,
    )
    for generation, run in enumerate(models):
        for attempt in ("initial", "certify"):
            trial.stage(resolve(run), demo_rows(), attempt)
        approval = trial.approve(trial.candidate(run), "reviewer", expires)
        trial.deploy(approval, "ops", generation)

    models["second"] = b"changed"
    start = perf_counter()
    try:
        trial.active()
    except ValueError as error:
        if "mismatched evidence" not in str(error):
            raise
    else:
        raise RuntimeError("Failed to detect an altered model")
    restored = trial.rollback("ops", 2)
    if trial.active() != restored or not restored.approval:
        raise RuntimeError("Recovery failed. Return to manual review.")
    evidence = restored.approval.candidate.evidence
    if evidence != resolve("first") or evidence.rows_digest != batch_digest(demo_rows()):
        raise RuntimeError("Wrong recovered batch")
    return {
        "simulated": True,
        "generation": restored.generation,
        "restored_run": evidence.run_id,
        "recovery_seconds": perf_counter() - start,
        "batch_digest": evidence.rows_digest,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    args = parser.parse_args()
    args.workspace.mkdir(parents=True, exist_ok=False)
    print(json.dumps(rehearse(args.workspace), sort_keys=True))
