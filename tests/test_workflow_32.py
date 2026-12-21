"""Score a later batch by verified artifact identity, without new outcomes or training."""

import json
from hashlib import sha256
from pathlib import Path

import joblib
import pytest
from ml_contracts.workflow import WorkflowSpec
from ml_delivery import intake

DRAFT = Path(__file__).parent / "fixtures/workflow/renewal.json"
NOW = "1994-02-10T00:00:00Z"


def _batch() -> tuple[WorkflowSpec, bytes]:
    """The approved eight-key batch uses features available at prediction time."""
    draft = json.loads(DRAFT.read_bytes())
    data = draft["data"]
    data.update(
        source="batch.csv",
        cutoff=NOW,
        target=None,
        positive=None,
        mature_at=None,
        expected_rows=8,
        totals=[],
        fields=data["fields"][:-1],
    )
    draft.update(
        mode="score",
        split={"strategy": "batch"},
        model={"task": "classification", "artifact_run": "fit"},
        evaluation={"primary": None, "baseline": None},
    )
    values = (1, 3, 5, 10, 12, 17, 23, 26)
    rows = [f"b{i:03d},{NOW},{value},{NOW}" for i, value in enumerate(values)]
    return WorkflowSpec.model_validate_json(json.dumps(draft)), (
        "Account,Date,Sessions,Known\n" + "\n".join(rows)
    ).encode()


@pytest.mark.parametrize("mapped", [False, True])
def test_score(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mapped: bool) -> None:
    """Reject stale pins before reload, and changed keys or outcomes before analysis."""
    from ml_delivery.model_io import _check_panel
    from ml_delivery.workflow_model import fit_bundle
    from ml_delivery.workflow_score import inspect_batch, score
    from ml_framework import Model
    from ml_framework.promotion_evidence import assemble_analysis

    draft = json.loads(DRAFT.read_bytes())
    if mapped:
        draft["calibration"] = dict(
            mode="isotonic-clip-v1", partition="development_tail", rows=200, minimum_per_class=20
        )
        draft["evaluation"].update(
            primary="brier", direction="minimize", policy="probability", secondary=["roc_auc"]
        )
    fit = WorkflowSpec.model_validate_json(json.dumps(draft))
    folder = tmp_path / "fixture"
    intake.init_decision(folder, rows=1500)
    bundle = fit_bundle(fit, (folder / "example.csv").read_bytes())
    digest = sha256(bundle).hexdigest()
    spec, source = _batch()

    def denied(*args: object, **kwargs: object) -> None:
        """Neither fitting nor an untrusted reload is allowed."""
        raise AssertionError("denied")

    monkeypatch.setattr(Model, "fit", denied)
    counts = inspect_batch(spec, source)
    assert counts == {"train": 0, "validation": 0, "audit": 0, "purged": 0, "score": 8}
    panel = score(spec, source, fit_spec=fit, bundle=bundle, model_digest=digest)
    saved = json.loads(panel)
    assert saved["calibrated"] is mapped
    assert len(saved["rows"]) == 8 and all(
        set(r) == {"key", "unit", "probability"} for r in saved["rows"]
    )
    _check_panel(panel, counts)
    record = assemble_analysis(
        run_id="scored",
        spec=spec,
        config_id=spec.digest(),
        source_digest=sha256(source).hexdigest(),
        runtime_digest="2" * 64,
        model_digest=digest,
        panel=panel,
        elapsed_seconds=1.0,
    )
    assert not record.metrics and record.decision.verdict == "unavailable"
    assert record.data.score == record.data.delivered == 8
    saved["rows"][0]["key"] = "replaced"
    with pytest.raises(ValueError):
        _check_panel(json.dumps(saved).encode(), counts)
    monkeypatch.setattr(joblib, "load", denied)
    with pytest.raises(ValueError):
        score(spec, source, fit_spec=fit, bundle=bundle[:-1], model_digest=digest)
    for bad in (
        source.replace(b"b001", b"b002"),
        source.replace(b",1,1994-02-10", b",1,1994-02-11"),
        source + b"\nlate",
    ):
        with pytest.raises(ValueError):
            score(spec, bad, fit_spec=fit, bundle=bundle, model_digest=digest)


def test_batch_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A pinned fit is mandatory. An eight-row scoring run cannot claim performance."""
    from ml_delivery import Workflow

    root = tmp_path / "example"
    intake.init_decision(root, rows=1500)
    monkeypatch.chdir(root)
    spec, raw = _batch()
    doc = spec.model_dump(mode="json")
    Path("batch.csv").write_bytes(raw)
    model = (
        Workflow.draft(template="renewal", workspace="work").run(request_id="fit").require_success()
    )
    doc["model"]["artifact_run"] = model.require_run_id()
    result = Workflow.from_draft(doc, workspace="work").run(request_id="score").require_success()
    assert result.decision and result.decision["verdict"] == "unavailable"
    assert result.artifact_id == model.artifact_id
    assert result.details["split_counts"]["score"] == 8
    assert result.run_id != model.run_id
