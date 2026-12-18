"""Frozen comparisons use the same catalog, bindings and evidence on every retry."""

from pathlib import Path

import pytest
from ml_contracts import canonical_digest
from ml_delivery.execution import Execution, RunIdentity
from ml_framework import algorithm_catalog as catalog
from ml_framework.search_space import SearchSpace


def test_legacy_catalog_and_execution(tmp_path: Path) -> None:
    assert catalog.SearchSpace is SearchSpace
    for entry in catalog.ALGORITHMS:
        for task in entry.tasks:
            assert catalog.resolve(entry.id, task)[0] == entry
    identity = RunIdentity(run_id="replay", snapshot_id="snap")
    inputs = {"snapshot": "a", "runtime": "b"}
    with pytest.raises(RuntimeError), Execution(tmp_path, identity, inputs) as run:
        raise RuntimeError("simulated crash")
    with Execution(tmp_path, identity, inputs) as run:
        assert run.start.attempt == 2
        run.finish("{}")
    with Execution(tmp_path, identity, inputs) as run:
        assert run.start.cached_json == "{}"
        assert run.binding == canonical_digest({"snapshot": "a", "runtime": "b"})
    with pytest.raises(ValueError), Execution(tmp_path, identity, {"runtime": "changed"}):
        pytest.fail("changed binding accepted")


def test_sealed_assessment(tmp_path: Path) -> None:
    from ml_delivery.assessment import evaluate, example, freeze, inspect_result

    plan, panel = example()
    digest = freeze(tmp_path, plan)
    result = evaluate(tmp_path, digest, panel)
    assert result.units == 6 and result.rows == 12 and not result.blockers
    assert inspect_result(tmp_path, result.digest()) == result
    with pytest.raises(ValueError, match="consumed"):
        evaluate(tmp_path, digest, panel)
    altered = plan.model_copy(update={"seed": 321})
    with pytest.raises(ValueError, match="consumed"):
        evaluate(tmp_path, freeze(tmp_path, altered), panel)
    with pytest.raises(ValueError):
        evaluate(tmp_path, digest, panel[:-1])


def test_invalid_panel_and_evidence(tmp_path: Path) -> None:
    from datetime import timedelta

    from ml_delivery.assessment import Plan, compare, evaluate, example, freeze, inspect_result

    plan, panel = example()
    first = plan.population[0]
    for change in (
        {"available": first.cutoff + timedelta(days=1)},
        {"mature_at": plan.evaluation_time + timedelta(days=1)},
        {"entity": "previous"},
    ):
        with pytest.raises(ValueError):
            Plan.model_validate(
                plan.model_copy(
                    update={"population": (first.model_copy(update=change), *plan.population[1:])}
                )
            )
    assert compare(plan.model_copy(update={"required_groups": ("missing",)}), panel).blockers
    assert compare(plan.model_copy(update={"min_units": 100}), panel).blockers
    one = plan.model_copy(
        update={
            "population": tuple(m.model_copy(update={"entity": "single"}) for m in plan.population)
        }
    )
    assert "insufficient independent units" in compare(one, panel).blockers
    digest = evaluate(tmp_path, freeze(tmp_path, plan), panel).digest()
    (tmp_path / "assessments" / "results" / digest).write_text("{}")
    with pytest.raises(ValueError):
        inspect_result(tmp_path, digest)


def test_guide_from_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import json

    from ml_delivery.assessment import example
    from ml_delivery.cli import main

    plan, panel = example()
    src = tmp_path / "plan.json"
    src.write_text(plan.model_dump_json())
    scores = tmp_path / "panel.json"
    scores.write_text(json.dumps([p.model_dump() for p in panel]))
    start = ["--workspace", str(tmp_path)]
    assert main([*start, "freeze-plan", "--input", str(src)]) == 0
    key = json.loads(capsys.readouterr().out)["plan"]
    assert main([*start, "evaluate", "--plan", key, "--panel", str(scores)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert main([*start, "inspect", "--candidate", data["candidate"]]) == 0
    assert json.loads(capsys.readouterr().out) == data


def test_one_series_cannot_support_a_forecast_gain() -> None:
    import numpy as np
    from ml_delivery.forecast_demo import forecast_policy
    from ml_framework.promotion_evidence import forecast_gain

    assert (
        forecast_gain(forecast_policy(), np.array([0.1]), np.array([1.0]), 10000, "single") is None
    )
    with pytest.raises(ValueError):
        forecast_gain(forecast_policy(), np.array([0.1]), np.array([1.0, 2.0]), 10000, "different")


def test_overlapping_panels_claim_all_or_none(tmp_path: Path) -> None:
    from ml_delivery.assessment import evaluate, example, freeze

    plan, panel = example()
    first = plan.model_copy(update={"population": plan.population[:8]})
    overlap = plan.model_copy(update={"seed": 99, "population": plan.population[7:][::-1]})
    remaining = plan.model_copy(update={"population": plan.population[8:]})
    evaluate(tmp_path, freeze(tmp_path, first), panel[:8])
    with pytest.raises(ValueError, match="consumed"):
        evaluate(tmp_path, freeze(tmp_path, overlap), panel[7:])
    # The refused panel contained new observations before reaching the conflict.
    assert evaluate(tmp_path, freeze(tmp_path, remaining), panel[8:]).rows == 4


def test_concurrent_claims_and_substituted_report(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from ml_delivery.assessment import Assessment, evaluate, example, freeze, inspect_result

    plan, panel = example()
    keys = [freeze(tmp_path, plan.model_copy(update={"seed": i})) for i in range(2)]
    barrier = Barrier(2)

    def evaluate_once(key: str) -> Assessment | None:
        barrier.wait(timeout=10)
        try:
            return evaluate(tmp_path, key, panel)
        except ValueError as error:
            assert "consumed" in str(error)
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        [result] = [x for x in pool.map(evaluate_once, keys) if x is not None]
    forged = result.model_copy(update={"gain": 3000.0})
    path = tmp_path / "assessments" / "results" / forged.digest()
    path.write_text(forged.model_dump_json())
    with pytest.raises(ValueError, match="seal"):
        inspect_result(tmp_path, forged.digest())
    assert inspect_result(tmp_path, result.digest()) == result


def test_cli_audit_inputs_are_private_and_unambiguous(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from ml_delivery.assessment import example, freeze
    from ml_delivery.cli import main

    plan, panel = example()
    key = freeze(tmp_path, plan)
    scores = tmp_path / "panel.json"
    valid = json.dumps([p.model_dump() for p in panel])
    start = ["--workspace", str(tmp_path), "--verbose"]
    args = [*start, "evaluate", "--plan", key, "--panel", str(scores)]
    for text in (
        '[{"key":"private-key","candidate":"private-value"}]',
        valid.replace('"actual": 0.0', '"actual": 1.0,"actual": 0.0'),
    ):
        scores.write_text(text)
        assert main(args) == 2
        output = capsys.readouterr()
        assert "private" not in output.err
        assert json.loads(output.err)["code"] == "INVALID_INPUT"
    scores.write_text(valid)
    assert main(args) == 0


def test_seal_survives_failed_report_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ml_delivery import assessment

    plan, panel = assessment.example()
    key = assessment.freeze(tmp_path, plan)

    def interrupted(path: Path, data: str) -> None:
        raise OSError("interrupted")

    monkeypatch.setattr(assessment, "_save", interrupted)
    with pytest.raises(OSError):
        assessment.evaluate(tmp_path, key, panel)
    with pytest.raises(ValueError, match="consumed"):
        assessment.evaluate(tmp_path, key, panel)
