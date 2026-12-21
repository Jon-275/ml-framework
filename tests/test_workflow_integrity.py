"""Decision inputs are confined to the declared partition and coherent observations."""

import csv
import io
import json

import pytest
from ml_contracts.workflow import WorkflowSpec
from ml_delivery.workflow_compare import inspect_supplied
from ml_delivery.workflow_tabular import execute
from tests.test_workflow_40 import observations, profile
from tests.test_workflow_supplied import panel


def test_audit_features() -> None:
    """Changing a reserved feature changes inventory but never the review threshold result."""
    design = profile("regression").model_dump(mode="json")
    design["evaluation"]["minimum_improvement"] = 29.95
    spec = WorkflowSpec.model_validate_json(json.dumps(design))
    records = []
    for value in (b"1", b"2"):
        lines = observations().splitlines()
        fields = lines[-1].split(b",")
        fields[2] = value
        lines[-1] = b",".join(fields)
        _, _, record = execute(
            spec,
            b"\n".join(lines) + b"\n",
            run_id="cost",
            config_id=spec.digest(),
            runtime_digest="c" * 64,
        )
        records.append(record)
    a, b = records
    assert a.reproduction.input != b.reproduction.input
    assert a.metrics[0].uncertainty == b.metrics[0].uncertainty
    assert a.decision == b.decision


@pytest.mark.parametrize("task", ["regression", "forecast", "clustering"])
def test_event_gate(task: str) -> None:
    """An event minimum is meaningful only for classification."""
    doc = profile(task).model_dump(mode="json")
    doc["evaluation"]["min_events"] = 9999
    with pytest.raises(ValueError):
        WorkflowSpec.model_validate_json(json.dumps(doc))


def test_same_target_across_origins() -> None:
    """A later origin cannot change the actual of an existing observation."""
    doc, raw = panel("forecasting")
    rows = list(csv.reader(io.StringIO(raw.decode())))
    for index, item in enumerate(rows[1:]):
        row = item.copy()
        row[0] = "b" + row[0]
        row[2] = "2025-01-01T01:00:00Z"
        if index % 2 == 0:
            row[3] = "110"
        rows.append(row)
    stream = io.StringIO()
    csv.writer(stream).writerows(rows)
    doc["data"]["expected_rows"] = 24
    spec = WorkflowSpec.model_validate_json(json.dumps(doc))
    with pytest.raises(ValueError, match="conflicting actual"):
        inspect_supplied(spec, stream.getvalue().encode())


def test_seed_independent_of_bundle_and_audit() -> None:
    """Model receipts include source labels and trial times outside the inference sample."""
    from ml_contracts.workflow import Evaluation
    from ml_framework.assessment import compare_rankings
    from ml_framework.promotion_evidence import evaluate
    from tests.test_workflow_27 import renewal, scores

    rule = renewal().evaluation
    assert isinstance(rule, Evaluation)
    original = scores()
    other = json.loads(original)
    other["rows"][-1]["candidate"] = 0.7
    changed = json.dumps(other).encode()
    a = evaluate(original, rule, model_digest="a" * 64, config_id="c" * 64)
    b = evaluate(changed, rule, model_digest="b" * 64, config_id="e" * 64)
    assert a.candidate_digest != b.candidate_digest and a.metrics == b.metrics
    assert a.reference_digest == b.reference_digest
    x = compare_rankings(
        original, changed, config_id="c" * 64, candidate="a" * 64, reference="b" * 64, rule=rule
    )
    y = compare_rankings(
        changed, original, config_id="e" * 64, candidate="d" * 64, reference="b" * 64, rule=rule
    )
    assert x.config_id != y.config_id and x.panel_digest == y.panel_digest
    assert x.metrics == y.metrics


def test_small_cluster() -> None:
    """Even a full panel cannot disclose a singleton in either supplied partition."""
    from ml_delivery.workflow_compare import PANELS, analysis

    doc, data = panel("clustering")
    raw = data.replace(b"right", b"left").replace(b"left", b"right", 1)
    spec = WorkflowSpec.model_validate_json(json.dumps(doc))
    _, pairs = inspect_supplied(spec, raw)
    result = analysis("pair", spec, raw, PANELS.dump_json(pairs), "1" * 64)
    assert result.decision.verdict == "blocked"
    assert all(m.candidate is None and m.baseline is None for m in result.metrics)
