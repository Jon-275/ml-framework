"""Reconcile simulated policy comparisons to whole paths and integer outcomes."""

import json
import traceback
from fractions import Fraction
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ml_contracts import SimulationInputs, canonical_digest, load_contract
from ml_framework.simulation import (
    ComparisonPlan,
    Endpoint,
    PathOutcome,
    Submission,
    compare_policies,
)

RAW = Path(__file__).with_name("fixtures").joinpath("simulation.json").read_bytes()
PIN = "b8155b17117b15e82d5e8d9598a975e52077b9a9d4759c97d8250b9bc9c3b599"


def fixture() -> tuple[ComparisonPlan, Submission, Submission]:
    inputs = load_contract("simulation", RAW)
    assert isinstance(inputs, SimulationInputs)
    endpoint = Endpoint(
        name="balance", periods=3, period_unit="year", unit="usd", ticks_per_unit=100
    )
    plan = ComparisonPlan(
        scenario_digest=PIN,
        reference_policy="fixed",
        candidate_policy="indexed",
        endpoint=endpoint,
        lower_tail_ticks=10,
    )

    def submitted(policy: str, a: int, b: int) -> Submission:
        return Submission(
            policy=policy,
            source="simulated",
            scenario_digest=PIN,
            inputs=inputs,
            endpoint=endpoint,
            outcomes=(PathOutcome(path_id="a", ticks=a), PathOutcome(path_id="b", ticks=b)),
        )

    return plan, submitted("fixed", 12, 5), submitted("indexed", 10, 10)


@settings(max_examples=16, deadline=None)
@given(
    st.lists(
        st.sampled_from(["reverse", "duplicate", "stale", "missing", "swap", "retry"]),
        min_size=1,
        max_size=8,
    )
)
def test_replay_after_refusals(actions: list[str]) -> None:
    plan, x, y = fixture()
    pin = plan.digest()
    before = x.model_dump_json(), y.model_dump_json()
    result = compare_policies(plan, x, y, expected_digest=pin)
    assert [(d.path_id, d.ticks) for d in result.deltas] == [("a", -2), ("b", 5)]
    report = result.report
    assert (report.paths, report.path_periods, report.excluded) == (2, 6, 0)
    assert (report.reference_tail, report.candidate_tail) == (1, 2)
    assert report.total_delta_ticks == 3 and report.mean_delta_ticks == Fraction(3, 2)
    assert report.plan == plan and report.plan_digest == pin
    assert report.assumptions_revision == x.inputs.assumptions_revision == "r1"
    assert report.assumptions_digest == x.inputs.assumptions_digest
    assert report.reference_digest == canonical_digest({"a": 12, "b": 5})
    assert report.candidate_digest == canonical_digest({"a": 10, "b": 10})
    for action in actions:
        left, right = x, y
        if action == "reverse":
            reordered = x.inputs.model_copy(update={"paths": x.inputs.paths[::-1]})
            left = x.model_copy(update={"inputs": reordered, "outcomes": x.outcomes[::-1]})
        elif action == "duplicate":
            right = y.model_copy(update={"outcomes": (y.outcomes[1],) * 2})
        elif action == "stale":
            left = x.model_copy(update={"scenario_digest": "f" * 64})
        elif action == "missing":
            left = x.model_copy(update={"outcomes": x.outcomes[:1]})
            right = y.model_copy(update={"outcomes": y.outcomes[:1]})
        elif action == "swap":
            left, right = y, x
        if action in {"retry", "reverse"}:
            assert compare_policies(plan, left, right, expected_digest=pin) == result
        else:
            with pytest.raises(ValueError):
                compare_policies(plan, left, right, expected_digest=pin)
    assert (x.model_dump_json(), y.model_dump_json()) == before
    assert compare_policies(plan, x, y, expected_digest=pin) == result


def test_role_reversal_ties_and_binding() -> None:
    plan, x, y = fixture()
    first = compare_policies(plan, x, y, expected_digest=plan.digest())
    reverse = plan.model_copy(update={"reference_policy": "indexed", "candidate_policy": "fixed"})
    result = compare_policies(reverse, y, x, expected_digest=reverse.digest())
    assert [row.ticks for row in result.deltas] == [2, -5]
    assert (result.report.reference_tail, result.report.candidate_tail) == (2, 1)
    tied = y.model_copy(update={"outcomes": x.outcomes[::-1]})
    matches = compare_policies(plan, x, tied, expected_digest=plan.digest())
    assert [row.ticks for row in matches.deltas] == [0, 0]
    assert matches.report.candidate_digest != first.report.candidate_digest
    assert matches.report.candidate_digest == first.report.reference_digest
    assert first.report.reference_digest == result.report.candidate_digest
    assert first.report.direction == "candidate_minus_reference"
    assert first.report.tail_rule == "at_or_below"


def test_integer_extremes_and_one_long_path() -> None:
    plan, x, y = fixture()
    low, high = -(2**63), 2**63 - 1

    def outcomes(a: int, b: int) -> tuple[PathOutcome, ...]:
        return PathOutcome(path_id="a", ticks=a), PathOutcome(path_id="b", ticks=b)

    left = x.model_copy(update={"outcomes": outcomes(low, high)})
    right = y.model_copy(update={"outcomes": outcomes(high, low + 1)})
    compared = compare_policies(plan, left, right, expected_digest=plan.digest())
    assert compared.deltas[0].ticks == 2**64 - 1
    assert compared.report.mean_delta_ticks == Fraction(1, 2)
    data = json.loads(RAW)
    data["grid"] = list(range(1, 101))
    data["paths"] = [{"path_id": "a", "inputs": [{"period": p, "value": p} for p in data["grid"]]}]
    shared = load_contract("simulation", json.dumps(data))
    endpoint = plan.endpoint.model_copy(update={"periods": 100})
    long = plan.model_copy(update={"endpoint": endpoint, "scenario_digest": shared.digest()})

    def extend(batch: Submission) -> Submission:
        return batch.model_copy(
            update={
                "inputs": shared,
                "outcomes": batch.outcomes[:1],
                "endpoint": endpoint,
                "scenario_digest": shared.digest(),
            }
        )

    one = compare_policies(long, extend(left), extend(right), expected_digest=long.digest())
    assert (
        one.report.paths,
        one.report.path_periods,
        one.report.reference_tail,
        one.report.candidate_tail,
    ) == (1, 100, 1, 0)
    assert one.report.total_delta_ticks == 2**64 - 1


@pytest.mark.parametrize(
    "field",
    [
        "scenario_digest",
        "policy",
        "source",
        "periods",
        "period_unit",
        "ticks_per_unit",
        "unit",
        "name",
        "assumptions",
        "paths",
    ],
)
def test_reject_incompatible_or_relabelled_submissions(field: str) -> None:
    plan, x, y = fixture()

    def change(batch: Submission) -> Submission:
        if field == "assumptions":
            revised = batch.inputs.model_copy(update={"assumptions_revision": "r2"})
            return batch.model_copy(update={"inputs": revised})
        if field == "paths":
            return batch.model_copy(
                update={"inputs": batch.inputs.model_copy(update={"paths": batch.inputs.paths[:1]})}
            )
        if field in {"policy", "source", "scenario_digest"}:
            return batch.model_copy(
                update={field: "e" * 64 if field == "scenario_digest" else "observed"}
            )
        revised_endpoint = plan.endpoint.model_copy(
            update={field: 4 if field in {"periods", "ticks_per_unit"} else "other"}
        )
        return batch.model_copy(update={"endpoint": revised_endpoint})

    for a, b in ((x, change(y)), (change(x), y), (change(x), change(y))):
        with pytest.raises(ValueError):
            compare_policies(plan, a, b, expected_digest=plan.digest())


def test_freeze_plan_and_verify_horizon() -> None:
    plan, x, y = fixture()
    with pytest.raises(ValueError):
        compare_policies(
            plan.model_copy(update={"lower_tail_ticks": 11}), x, y, expected_digest=plan.digest()
        )
    for field, value in (("periods", 2), ("period_unit", "month")):
        alternate = plan.endpoint.model_copy(update={field: value})
        wrong = plan.model_copy(update={"endpoint": alternate})
        with pytest.raises(ValueError):
            compare_policies(
                wrong,
                x.model_copy(update={"endpoint": alternate}),
                y.model_copy(update={"endpoint": alternate}),
                expected_digest=wrong.digest(),
            )
    alternative = plan.model_copy(update={"lower_tail_ticks": 9})
    result = compare_policies(alternative, x, y, expected_digest=alternative.digest())
    assert (result.report.reference_tail, result.report.candidate_tail) == (1, 0)


def test_private_errors_and_details() -> None:
    plan, x, y = fixture()
    marker = "private_marker"
    extra = PathOutcome(path_id=marker, ticks=987654321)
    for bad in (
        extra,
        *(
            extra.model_copy(update={"ticks": v})
            for v in [None, True, 1.0, 2**63, -(2**63) - 1, marker]
        ),
    ):
        changed = y.model_copy(update={"outcomes": (*y.outcomes, bad)})
        with pytest.raises(ValueError) as exc:
            compare_policies(plan, x, changed, expected_digest=plan.digest())
        assert marker not in "".join(traceback.format_exception(exc.value))
    duplicate = y.model_copy(update={"outcomes": (y.outcomes[0],) * 2})
    with pytest.raises(ValueError, match="1 missing, 1 repeated, 0 extra"):
        compare_policies(plan, x, duplicate, expected_digest=plan.digest())
    private = SimulationInputs.model_validate_json(
        RAW.replace(b'"path_id": "a"', b'"path_id": "private_marker"')
    )
    modified = plan.model_copy(update={"scenario_digest": private.digest()})

    def rename(batch: Submission) -> Submission:
        return batch.model_copy(
            update={
                "inputs": private,
                "scenario_digest": private.digest(),
                "outcomes": (extra, batch.outcomes[1]),
            }
        )

    result = compare_policies(modified, rename(x), rename(y), expected_digest=modified.digest())
    output = (
        repr(rename(x))
        + repr(extra)
        + repr(result)
        + repr(result.deltas)
        + result.report.model_dump_json()
    )
    assert marker not in output and "987654321" not in output


@pytest.mark.parametrize("invalid", [True, False, None, 1.0, "2", 2**63, -(2**63) - 1])
def test_reject_non_integer_or_unrepresentable_ticks_on_existing_path(invalid: object) -> None:
    plan, x, y = fixture()
    with pytest.raises(ValueError):
        ComparisonPlan.model_validate(plan.model_copy(update={"lower_tail_ticks": invalid}))
    bad = x.outcomes[0].model_copy(update={"ticks": invalid})
    changed = x.model_copy(update={"outcomes": (bad, x.outcomes[1])})
    with pytest.raises(ValueError):
        compare_policies(plan, changed, y, expected_digest=plan.digest())
    with pytest.raises(ValueError):
        compare_policies(
            plan.model_copy(update={"lower_tail_ticks": invalid}),
            x,
            y,
            expected_digest=plan.digest(),
        )


def test_deterministic_permutations_and_both_sides_of_cutoff() -> None:
    plan, x, y = fixture()
    y = y.model_copy(
        update={
            "outcomes": (PathOutcome(path_id="a", ticks=10), PathOutcome(path_id="b", ticks=11))
        }
    )
    for batch in (x, y):
        for change in ("inputs", "outcomes"):
            reversed_batch = batch.model_copy(
                update={
                    change: batch.outcomes[::-1]
                    if change == "outcomes"
                    else batch.inputs.model_copy(update={"paths": batch.inputs.paths[::-1]})
                }
            )
            result = compare_policies(
                plan,
                reversed_batch if batch is x else x,
                reversed_batch if batch is y else y,
                expected_digest=plan.digest(),
            )
            assert result == compare_policies(plan, x, y, expected_digest=plan.digest())
            assert [(d.path_id, d.ticks) for d in result.deltas] == [("a", -2), ("b", 6)]
            assert result.report.candidate_tail == 1


def test_exact_total_beyond_unsigned_range_and_repeated_policy() -> None:
    plan, x, y = fixture()
    low = tuple(out.model_copy(update={"ticks": -(2**63)}) for out in x.outcomes)
    high = tuple(out.model_copy(update={"ticks": 2**63 - 1}) for out in y.outcomes)
    report = compare_policies(
        plan,
        x.model_copy(update={"outcomes": low}),
        y.model_copy(update={"outcomes": high}),
        expected_digest=plan.digest(),
    ).report
    assert report.total_delta_ticks == 2 * (2**64 - 1)
    assert type(report).model_validate_json(report.model_dump_json()) == report
    with pytest.raises(ValueError, match="policy"):
        ComparisonPlan.model_validate(
            plan.model_copy(update={"candidate_policy": plan.reference_policy})
        )
