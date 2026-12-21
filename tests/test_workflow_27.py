"""A complete independent decision at the exact declared boundary."""

import json
from pathlib import Path
from typing import Any

import pytest
from ml_contracts.analysis import AnalysisRecord, Measures
from ml_contracts.workflow import Evaluation, WorkflowSpec
from ml_framework.promotion_evidence import evaluate


def renewal() -> WorkflowSpec:
    """Read the portable renewal specification."""
    path = Path(__file__).parent / "fixtures/workflow/renewal.json"
    return WorkflowSpec.model_validate_json(path.read_bytes())


def scores() -> bytes:
    """An artificial classifier with perfect validation ranking and sealed reserves."""
    rows = []
    for i in range(1500):
        part = "train" if i < 900 else "validation" if i < 1200 else "audit"
        rows.append(
            dict(
                key=str(i),
                unit=str(i),
                partition=part,
                label=i % 2 if part == "validation" else None,
                candidate=0.8 if i % 2 else 0.2,
                baseline=0.5,
            )
        )
    return json.dumps(
        dict(counts=dict(train=900, validation=300, audit=300, purged=0), rows=rows)
    ).encode()


def test_c07() -> None:
    """Only the unrounded comparison may drive eligibility."""
    from ml_contracts.promotion import decide

    rule = renewal().evaluation
    assert isinstance(rule, Evaluation)
    result = evaluate(scores(), rule, model_digest="a" * 64, config_id="b" * 64)
    assert decide(None, rule).verdict == "unavailable"
    assert decide(result, rule).verdict == "eligible_for_review"
    for lower, expected in [
        (0.01999996, "retain_baseline"),
        (0.02, "eligible_for_review"),
        (0.0, "retain_baseline"),
    ]:
        raw = result.model_dump(mode="json")
        metric = raw["metrics"][0]
        metric.update(gain=lower, candidate=0.5 + lower)
        metric["uncertainty"]["lower"] = lower
        changed = Measures.model_validate_json(json.dumps(raw))
        decision = decide(changed, rule)
        assert decision.verdict == expected
        if lower == 0.01999996:
            assert "0.01999996 < 0.02" in decision.summary
    changed_rule = rule.model_copy(update={"minimum_improvement": 0.9})
    assert decide(result, changed_rule).verdict == "blocked"
    raw = result.model_dump(mode="json")
    raw["metrics"][0]["uncertainty"].update(usable=999, omitted=1)
    assert decide(Measures.model_validate_json(json.dumps(raw)), rule).verdict == "blocked"


def test_support() -> None:
    """A gain of USD 3 does not remedy any missing support."""
    from ml_contracts.promotion import decide

    data = json.loads(
        (Path(__file__).parent / "fixtures/workflow/expenses-analysis.json").read_bytes()
    )
    rule = Evaluation(
        policy="expenses",
        baseline="supplied",
        primary="mae",
        direction="minimize",
        secondary=(),
        operating_threshold=None,
        minimum_improvement=1,
        min_rows=7,
        min_units=10,
        min_events=0,
        independent_unit="business",
        weight="entity",
        alpha=0.05,
        bootstrap_resamples=1000,
        uncertainty="paired_order",
        seed=7,
        slices=("all",),
        min_group_units=8,
        multiplicity="primary_only",
    )
    metric = AnalysisRecord.model_validate_json(json.dumps(data)).metrics[0]
    result = Measures(
        metrics=(metric.model_copy(update={"source": "a" * 64}),),
        train=0,
        audit=0,
        validation=6,
        purged=0,
        rule_digest=rule.digest(),
        panel_digest="a" * 64,
        candidate_digest="b" * 64,
        reference_digest="c" * 64,
        config_id="d" * 64,
    )
    decision = decide(result, rule)
    assert metric.gain == 3 and decision.verdict == "blocked"
    assert len(decision.blockers) == 3 and "10" in " ".join(decision.blockers)


def assemble(**changes: Any) -> AnalysisRecord:
    """Bridge a real spec and a verified prediction fixture into the assembly API."""
    from ml_framework.promotion_evidence import assemble_analysis

    spec = renewal()
    args: dict[str, Any] = dict(
        run_id="run1",
        spec=spec,
        config_id=spec.digest(),
        source_digest="a" * 64,
        model_digest="b" * 64,
        runtime_digest="c" * 64,
        panel=scores(),
        elapsed_seconds=2.5,
    )
    return assemble_analysis(**(args | changes))


def test_assembly() -> None:
    """Require immutable evidence, provenance, omission reasons and no deployment."""
    record = assemble()
    assert record == assemble() and record == AnalysisRecord.model_validate_json(record.canonical())
    assert record.analysis_id != assemble(run_id="run2").analysis_id
    assert record.decision.verdict == "eligible_for_review"
    assert record.data.validation == 300 and record.data.source == 1500
    assert record.metrics[0].uncertainty.lower == 0.5 and record.metrics[1].candidate == 1
    assert record.modules.C09.status == "inapplicable"
    assert record.reproduction.config == renewal().digest()
    assert record.run_id == "run1"
    assert record.decision.owner == renewal().purpose.reviewer
    assert "2.5" in record.reproduction.runtime
    assert "activation" in record.reproduction.usage.lower()
    one = json.loads(scores())
    for row in one["rows"]:
        if row["partition"] == "validation":
            row["label"] = 0
    withheld = assemble(panel=json.dumps(one).encode())
    assert withheld.decision.verdict == "blocked" and withheld.metrics[0].gain is None
    assert "one class" in " ".join(withheld.decision.blockers).lower()
    assert withheld.modules.C06.status == "blocked"
    assert withheld.analysis_id != record.analysis_id


@pytest.mark.parametrize(
    "changes",
    [
        {"elapsed_seconds": -1},
        {"runtime_digest": "missing"},
        {"config_id": "0" * 64},
        {"source_digest": "x"},
        {"elapsed_seconds": float("nan")},
    ],
)
def test_invalid_assembly(changes: dict[str, Any]) -> None:
    """Refuse a mismatch or absent lineage."""
    with pytest.raises(ValueError):
        assemble(**changes)


def test_inconsistent_claim() -> None:
    """An altered seed or untrusted unit count cannot justify a recommendation."""
    from ml_contracts.promotion import decide

    rule = renewal().evaluation
    assert isinstance(rule, Evaluation)
    result = evaluate(scores(), rule, model_digest="a" * 64, config_id="b" * 64)
    for section, key, value in (
        ("uncertainty", "seed", "9"),
        ("support", "units", 8),
        ("support", "events", 299),
    ):
        raw = result.model_dump(mode="json")
        for metric in raw["metrics"]:
            metric[section][key] = value
        decision = decide(Measures.model_validate_json(json.dumps(raw)), rule)
        assert decision.verdict == "blocked"
    withheld = decide(result, rule, min_cell=151)
    assert withheld.verdict == "blocked"
    assert "150" not in withheld.model_dump_json()
