"""Independent checks of the synthetic study and its refusal paths."""

import io
import json
from dataclasses import replace
from datetime import timedelta
from fractions import Fraction
from unittest.mock import patch

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ml_contracts import canonical_digest
from ml_framework import assessment, resampling
from scripts import check_repeated_measures as study


@given(st.lists(st.sampled_from(["drop", "duplicate", "reverse", "retry", "timeout"]), max_size=10))
@settings(max_examples=25, deadline=None)
def test_only_complete_submissions_survive_edits_and_retries(steps: list[str]) -> None:
    plan, original = study.fixture()
    rows = original
    for step in steps:
        if step == "drop":
            rows = rows[1:]
        elif step == "duplicate":
            rows += rows[:1]
        elif step == "reverse":
            rows = rows[::-1]
        elif step == "timeout":
            out = io.StringIO()
            with patch.object(assessment, "compare", side_effect=TimeoutError("private")):
                assert study.main(out, io.StringIO()) == 1
            assert not out.getvalue()
        else:
            rows = original
    coverage = study.audit(plan, rows)
    assert coverage.matched == len({row.key for row in rows})
    if sorted(rows, key=lambda r: r.key) == sorted(original, key=lambda r: r.key):
        assert not coverage.blockers
        assert study.compare(plan, rows) == study.compare(plan, original)
    else:
        assert coverage.blockers
        with patch.object(assessment, "compare") as engine, pytest.raises(study.Discrepancy):
            study.compare(plan, rows)
        engine.assert_not_called()


def test_protocol_cannot_be_revised_together_with_submissions() -> None:
    plan, rows = study.fixture()
    member, *rest = plan.population
    for edits in ({"entity": "u10"}, {"outcome_at": member.outcome_at + timedelta(seconds=1)}):
        changed = plan.model_copy(update={"population": (member.model_copy(update=edits), *rest)})
        assert study.audit(changed, rows).matched == 109
        with pytest.raises(study.Discrepancy):
            study.compare(changed, rows)
    shortened = plan.model_copy(update={"population": tuple(rest)})
    assert study.audit(shortened, rows[1:]).blockers == ("changed plan", "missing pair")
    for proposal, panel in (
        (shortened, rows[1:]),
        (plan.model_copy(update={"seed": 8}), rows),
        (plan, (*rows, rows[0].model_copy(update={"key": "extra"}))),
        (plan, (rows[0].model_copy(update={"actual": 1.0}), *rows[1:])),
    ):
        with pytest.raises(study.Discrepancy):
            study.compare(proposal, panel)


def test_multiplicities_and_quantiles() -> None:
    assert study.gains(0) == (Fraction(-2), Fraction(-2))
    assert study.gains(1) == (Fraction(-19, 11), Fraction(80, 110))
    assert study.gains(11) == (Fraction(1), Fraction(1))
    assert Fraction(10, 11) ** 11 > Fraction(1, 20)
    values = list(map(Fraction, reversed(range(1000))))
    assert study.bounds(values, values, Fraction(100)) == (Fraction(49), Fraction(999, 20))
    assert study.bounds(values, values, Fraction(42)) == (Fraction(49), Fraction(42))


def test_complete_report() -> None:
    out, err = io.StringIO(), io.StringIO()
    assert study.main(out, err) == 0 and not err.getvalue()
    report = json.loads(out.getvalue())
    assert report["result"] == "Synthetic arithmetic reconciled. Population inference withheld."
    assert report["entity"]["gain"] == pytest.approx(-19 / 11, abs=1e-12)
    assert report["row"]["gain"] == pytest.approx(80 / 110, abs=1e-12)
    assert report["entity"]["lower_95"] == report["row"]["lower_95"] == -2
    assert report["row"]["usable"] == 1000
    assert report["entity"]["groups"] == [["absent", 0], ["all", 11]]
    assert report["entity"]["blockers"] == ["insufficient group absent", "gain not established"]
    refusals = report["refusals"]
    assert refusals["duplicate"]["matched"] == refusals["removed"]["matched"] == 109
    assert refusals["duplicate"]["blockers"] == [
        "duplicate pair",
        "insufficient clusters",
        "missing pair",
    ]
    for case in ("common_shock", "unknown"):
        assert refusals[case]["matched"] == 30
        assert refusals[case]["blockers"] == ["unsupported dependence"]
    assert all(control["attempted"] == 0 for control in refusals.values())


@pytest.mark.parametrize(
    "edits",
    [
        {"gain": float("nan")},
        {"lower_95": -2 + 2e-12},
        {"blockers": ()},
        {"rows": 109},
        {"plan_digest": "private"},
        {"panel_digest": "private"},
    ],
)
def test_assessment_drift_withholds_output(edits: dict[str, object]) -> None:
    result = assessment.compare(*study.fixture()).model_copy(update=edits)
    with patch.object(assessment, "compare", return_value=result):
        assert_withheld()


def assert_withheld() -> None:
    out, err = io.StringIO(), io.StringIO()
    assert study.main(out, err) == 1
    assert not out.getvalue() and "withheld" in err.getvalue() and "private" not in err.getvalue()


def test_missing_draw_refusal_or_unexpected_error_withholds_output() -> None:
    with patch.object(study, "tabular_gain", side_effect=RuntimeError("private")):
        assert_withheld()
    with patch.object(study, "tabular_gain", return_value=None):
        assert_withheld()
    with patch.object(study, "tabular_gain", return_value=study.promotion(*study.fixture())):
        assert_withheld()
    original = resampling.cluster_interval

    def invalid(
        plan: resampling.ClusterPlan, rows: tuple[resampling.PairedLoss, ...]
    ) -> resampling.ClusterInterval:
        return replace(original(plan, rows), lower_95=-2)

    with patch.object(resampling, "cluster_interval", invalid):
        assert_withheld()


def test_output_error_is_a_failure() -> None:
    out = io.StringIO()
    with patch.object(out, "write", return_value=1):
        assert study.main(out, io.StringIO()) == 1
    out = io.StringIO()
    with patch.object(out, "flush", side_effect=OSError("private")):
        assert study.main(out, io.StringIO()) == 1


def test_mislabeled_experimental_control_is_withheld() -> None:
    original = resampling.cluster_interval

    def mislabeled(
        plan: resampling.ClusterPlan, rows: tuple[resampling.PairedLoss, ...]
    ) -> resampling.ClusterInterval:
        return replace(original(plan, rows), unit="private", independent_declared=True)

    with patch.object(resampling, "cluster_interval", mislabeled):
        assert_withheld()


@pytest.mark.parametrize(
    "edits",
    [
        {"lower_bound": -2.001},
        {"gain": float("inf")},
        {"events": 10},
        {"resamples": 999},
    ],
)
def test_promotion_drift_withholds_output(edits: dict[str, object]) -> None:
    result = study.promotion(*study.fixture()).model_copy(update=edits)

    def altered(*args: object, **kwargs: object) -> object:
        observe = kwargs["record_usable"]
        assert callable(observe)
        observe(1000)
        return result

    with patch.object(study, "tabular_gain", altered):
        assert_withheld()


def test_reference_multiplicities_match_draws_of_entity_labels() -> None:
    """A shared lower bound could hide a change in seed or entity order."""
    labels = [f"u{i}" for i in range(11)]
    digest = canonical_digest({"bootstrap": {"study": "unequal-history"}})
    expected: list[int] = []
    for seed, order in ((7, sorted(labels)), (int(digest[:16], 16), labels)):
        sample = np.random.default_rng(seed).choice(order, size=(1000, 11))
        expected.extend(np.count_nonzero(sample == "u10", axis=1).tolist())
    with patch.object(study, "gains", wraps=study.gains) as observed:
        study.reference()
    assert [call.args[0] for call in observed.call_args_list] == expected
