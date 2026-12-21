"""Only complete, comparable development trials may select the deployed parameters."""

import csv
import io
import json
from pathlib import Path
from typing import Any

import pytest
from ml_contracts.workflow import WorkflowSpec
from ml_delivery import intake

DRAFT = Path(__file__).parent / "fixtures/workflow/renewal.json"


def test_c09(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rebuild nine fold models and one final model, then perturb every held-out label."""
    from ml_delivery import selection
    from ml_delivery.model_io import _check_panel
    from ml_delivery.workflow_model import IncompleteSearch, fit_bundle, predict_panel
    from ml_framework import Model
    from ml_framework.model import FittedBundle
    from ml_framework.promotion_evidence import assemble_analysis

    draft = json.loads(DRAFT.read_bytes())
    draft["tuning"] = dict(
        mode="grid",
        space={"C": [0.1, 1.0, 10.0]},
        folds=3,
        strategy="forward",
        objective="roc_auc",
        aggregation="equal_fold_mean",
        blocks="equal_expanding",
        seed=42,
        trials=3,
        timeout_seconds=90,
        tie="first_declared",
        stop="complete_or_block",
    )
    spec = WorkflowSpec.model_validate_json(json.dumps(draft))
    folder = tmp_path / "fixture"
    intake.init_decision(folder, rows=1500)
    source = (folder / "example.csv").read_bytes()
    original = Model.fit
    fits: list[int] = []

    def observe(self: Model, *args: Any, **kwargs: Any) -> FittedBundle:
        """Count the explicit training inputs of every trial."""
        fits.append(len(args[0]))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Model, "fit", observe)
    panel = predict_panel(spec, source, fit_bundle(spec, source))
    assert fits == [225, 450, 675] * 3 + [900]
    saved = json.loads(panel)
    _check_panel(panel, saved["counts"])
    ledger = saved["selection"]
    assert ledger["winner"] == 0.1 and len(ledger["attempts"]) == 9
    record = assemble_analysis(
        run_id="tuned",
        spec=spec,
        config_id=spec.digest(),
        source_digest="1" * 64,
        runtime_digest="2" * 64,
        model_digest="3" * 64,
        panel=panel,
        elapsed_seconds=0.5,
    )
    assert record.modules.C09.status == "available" and "0.1" in record.modules.C09.detail
    ledger["attempts"].pop()
    with pytest.raises(ValueError, match="INTEGRITY_ERROR"):
        _check_panel(json.dumps(saved).encode(), saved["counts"])
    rows = list(csv.reader(io.StringIO(source.decode())))
    for row in rows[901:]:
        row[4] = str(1 - int(row[4]))
    shifted = io.StringIO()
    csv.writer(shifted).writerows(rows)
    payload = shifted.getvalue().encode()
    rerun = json.loads(predict_panel(spec, payload, fit_bundle(spec, payload)))
    assert rerun["selection"]["winner"] == ledger["winner"]
    assert [r["candidate"] for r in rerun["rows"]] == [r["candidate"] for r in saved["rows"]]

    def fail(*args: object, **kwargs: object) -> None:
        """A failed attempt cannot silently authorize other candidates."""
        raise ValueError("private input")

    monkeypatch.setattr(Model, "fit", fail)
    with pytest.raises(IncompleteSearch) as error:
        fit_bundle(spec, source)
    assert b"private input" not in error.value.ledger
    assert json.loads(error.value.ledger)["attempts"][-1]["status"] == "failed"
    monkeypatch.setattr(Model, "fit", original)
    ticks = iter([0, 90_000_000_000])
    monkeypatch.setattr(selection, "_clock", lambda: lambda: next(ticks, 90_000_000_000))
    with pytest.raises(IncompleteSearch) as error:
        fit_bundle(spec, source)
    assert json.loads(error.value.ledger)["attempts"][-1]["status"] == "timed_out"


def test_search_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run nine development fits from the public API and verify the committed procedure."""
    from ml_delivery import Workflow

    project = tmp_path / "example"
    intake.init_decision(project, rows=1500)
    monkeypatch.chdir(project)
    doc = json.loads(DRAFT.read_bytes())
    doc["tuning"] = dict(
        mode="grid",
        space={"C": [0.1, 1.0, 10.0]},
        folds=3,
        strategy="forward",
        objective="roc_auc",
        aggregation="equal_fold_mean",
        blocks="equal_expanding",
        seed=42,
        trials=3,
        timeout_seconds=90,
        tie="first_declared",
        stop="complete_or_block",
    )
    trial = Workflow.from_draft(doc, workspace="work").run(request_id="tuned").require_success()
    assert trial.report_id and trial.details["split_counts"]["validation"] == 300
    assert "0.1" in trial.report().markdown
