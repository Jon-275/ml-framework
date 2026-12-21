"""Exercise the private renewal pipeline through both sides of a trusted reload."""

import csv
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pytest
from ml_contracts.workflow import WorkflowSpec
from ml_delivery import intake

DRAFT = Path(__file__).parent / "fixtures/workflow/renewal.json"


def test_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Recover keyed scores and the training prior without opening reserved outcomes."""
    from ml_delivery.workflow_model import fit_bundle, predict_panel
    from ml_framework import Model
    from ml_framework.model import positive_probabilities
    from sklearn.metrics import roc_auc_score

    assert Model.__module__ == "ml_framework.model"
    values = np.array([[0.9, 0.1], [0.2, 0.8]])
    assert positive_probabilities([1, 0], values, 2) == (0.9, 0.2)
    assert positive_probabilities([0, 1], values, 2) == (0.1, 0.8)
    for bad in ([1, 1], [0], [0, 2]):
        with pytest.raises(ValueError):
            positive_probabilities(bad, values, 2)
    with pytest.raises(ValueError):
        positive_probabilities([0, 1], np.array([[0.1, np.nan]]), 1)
    spec = WorkflowSpec.model_validate_json(DRAFT.read_bytes())
    folder = tmp_path / "fixture"
    intake.init_decision(folder, rows=1500)
    source = (folder / "example.csv").read_bytes()
    rows = list(csv.reader(io.StringIO(source.decode())))
    expected = sum(int(row[4]) for row in rows[1:901]) / 900
    bundle = fit_bundle(spec, source)
    panel = predict_panel(spec, source, bundle)
    assert panel == predict_panel(spec, source, bundle)
    saved = json.loads(panel)
    assert saved["counts"] == {"train": 900, "validation": 300, "audit": 300, "purged": 0}
    assert len({p["key"] for p in saved["rows"]}) == len(saved["rows"]) == 1500
    assert {p["baseline"] for p in saved["rows"]} == {expected}
    assert all(p["label"] is None for p in saved["rows"] if p["partition"] != "validation")
    validation = [p for p in saved["rows"] if p["partition"] == "validation"]
    assert [p["label"] for p in validation] == [int(r[4]) for r in rows[901:1201]]
    assert roc_auc_score(
        [p["label"] for p in validation], [p["candidate"] for p in validation]
    ) == pytest.approx(0.861001, abs=1e-6)
    draft = json.loads(DRAFT.read_bytes())
    draft["model"].update(
        algorithm="sklearn.random-forest",
        parameters=dict(n_estimators=20, random_state=42, n_jobs=1),
    )
    other = WorkflowSpec.model_validate_json(json.dumps(draft))
    forest = fit_bundle(other, source)
    assert predict_panel(other, source, forest) != panel
    # Post-validation, even a nonnumeric sentinel in a reserve cell must not be parsed.
    for row in rows[1201:]:
        row[4] = "SEALED"
    changed = io.StringIO()
    csv.writer(changed).writerows(rows)
    revision = changed.getvalue().encode()
    newer = fit_bundle(spec, revision)
    assert panel == predict_panel(spec, revision, newer)

    def denied(*args: object) -> None:
        """Never deserialize a bundle with a stale binding or damaged payload."""
        raise AssertionError("unverified reload")

    monkeypatch.setattr(joblib, "load", denied)
    for config, raw, artifact in (
        (spec, revision, bundle),
        (other, source, bundle),
        (spec, source, bundle[:-1]),
    ):
        with pytest.raises(ValueError, match="bundle"):
            predict_panel(config, raw, artifact)


def test_no_training_or_audit_labels_in_prediction(tmp_path: Path) -> None:
    """Post-inspection fitting needs training labels alone, scoring exposes validation only."""
    from ml_delivery.workflow_model import fit_bundle, predict_panel

    spec = WorkflowSpec.model_validate_json(DRAFT.read_bytes())
    folder = tmp_path / "fixture"
    intake.init_decision(folder, rows=1500)
    rows = list(csv.reader(io.StringIO((folder / "example.csv").read_text())))
    rows[901][4] = "withheld"
    data = io.StringIO()
    csv.writer(data).writerows(rows)
    source = data.getvalue().encode()
    bundle = fit_bundle(spec, source)
    with pytest.raises(ValueError):
        predict_panel(spec, source, bundle)
    for row in rows[1:901]:
        row[4] = "0"
    data = io.StringIO()
    csv.writer(data).writerows(rows)
    with pytest.raises(ValueError, match="both classes"):
        fit_bundle(spec, data.getvalue().encode())


def test_group_membership_and_changed_predictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A grouped observation must have the same role after shuffling and reloading."""
    from ml_delivery.workflow_model import fit_bundle, predict_panel
    from ml_framework.model import FittedBundle

    draft = json.loads(DRAFT.read_bytes())
    draft["split"].update(strategy="group", training_window="all_train")
    spec = WorkflowSpec.model_validate_json(json.dumps(draft))
    folder = tmp_path / "fixture"
    intake.init_decision(folder, rows=1500)
    source = (folder / "example.csv").read_bytes()
    rows = list(csv.reader(io.StringIO(source.decode())))
    data = io.StringIO()
    csv.writer(data).writerows([rows[0], *reversed(rows[1:])])
    reverse = data.getvalue().encode()
    bundle = fit_bundle(spec, source)
    original = predict_panel(spec, source, bundle)
    assert original == predict_panel(spec, reverse, fit_bundle(spec, reverse))
    assert (
        intake.inspect_rows(source, spec).details["split_counts"] == json.loads(original)["counts"]
    )
    real_load = joblib.load

    def wrong_prior(stream: io.BytesIO) -> FittedBundle:
        """Simulate substitution after an otherwise valid readback."""
        fitted: FittedBundle = real_load(stream)
        fitted.baseline.class_prior_ = np.array([0.2, 0.8])
        return fitted

    monkeypatch.setattr(joblib, "load", wrong_prior)
    with pytest.raises(ValueError, match="predictions changed"):
        predict_panel(spec, source, bundle)
