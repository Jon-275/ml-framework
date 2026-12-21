"""Reproduce the frozen M12b exercise without adding a causal estimator."""

import csv
from collections import Counter
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import pytest
from ml_framework import assessment
from pydantic import ValidationError

GUIDE = Path(__file__).resolve().parents[1] / "engineering/roadmap/experiments.md"
UNITS = "ABCDEFGH"
type Observation = tuple[str, int, int]


def contrast(action: frozenset[str], observed: tuple[Observation, ...]) -> Fraction:
    """Read only assigned outcomes, one per frozen unit at day seven."""
    if len(action) != 4 or not action.issubset(UNITS):
        raise ValueError("invalid allocation")
    if Counter(unit for unit, _, _ in observed) != Counter(UNITS):
        raise ValueError("incomplete roster")
    if any(day != 7 for _, day, _ in observed):
        raise ValueError("wrong endpoint")
    treated = sum(points for unit, _, points in observed if unit in action)
    control = sum(points for unit, _, points in observed if unit not in action)
    return Fraction(treated, 4) - Fraction(control, 4)


@pytest.mark.parametrize(("scenario", "shift"), [("Constant increase", 2), ("No change", 0)])
def test_all_allocations_against_known_changes(scenario: str, shift: int) -> None:
    """Compare observed arm means with the complete table of possible outcomes."""
    lines = GUIDE.read_text().splitlines()
    inputs = [line for line in lines if line.startswith(f"| {scenario} |") and "," in line]
    assert len(inputs) == 1
    _, controls, actions, known = (cell.strip() for cell in inputs[0].strip("|").split("|"))
    baseline = tuple(map(int, controls.split(", ")))
    treatment = tuple(map(int, actions.split(", ")))
    assert baseline == tuple(range(1, 9))
    differences = [a - c for a, c in zip(treatment, baseline, strict=True)]
    assert differences == [shift] * 8
    target = Fraction(sum(differences), 8)
    assert int(known) == target

    estimates: dict[frozenset[str], Fraction] = {}
    for group in combinations(UNITS, 4):
        allocation = frozenset(group)
        observed = tuple(
            (unit, 7, treatment[i] if unit in allocation else baseline[i])
            for i, unit in enumerate(UNITS)
        )
        estimates[allocation] = contrast(allocation, observed)
        assert contrast(allocation, observed[::-1]) == estimates[allocation]
    assert len(estimates) == 70
    assert Counter(unit for group in estimates for unit in group) == dict.fromkeys(UNITS, 35)
    ledger = Path(__file__).with_name("fixtures") / "randomized-contrast.csv"
    with ledger.open(newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["action", "control", "constant_increase", "no_change"]
        entries = list(reader)
    assert len(entries) == 70
    assert [row["action"] for row in entries] == sorted("".join(sorted(g)) for g in estimates)
    for row in entries:
        assert None not in row
        arm = frozenset(row["action"])
        assert row["control"] == "".join(sorted(set(UNITS) - arm))
        assert Fraction(row[scenario.lower().replace(" ", "_")]) == estimates[arm]
    average = sum(estimates.values(), Fraction()) / len(estimates)
    assert average == target
    assert estimates[frozenset("ABCD")] == min(estimates.values()) == shift - 4
    assert estimates[frozenset("EFGH")] == max(estimates.values()) == shift + 4
    below = sum(value < 0 for value in estimates.values())
    equal = sum(value == 0 for value in estimates.values())
    above = sum(value > 0 for value in estimates.values())
    assert below + equal + above == 70
    summary = (
        f"| {scenario} | 70 | {below} | {equal} | {above} | {average} | {shift - 4} | {shift + 4} |"
    )
    assert [line for line in lines if line.startswith(f"| {scenario} | 70 |")] == [summary]


def test_corrupt_allocation_or_outcome_cannot_shorten_the_exercise() -> None:
    """Stop on an invalid submission and preserve the original for retry."""
    action = frozenset("ABCD")
    rows = tuple((unit, 7, i) for i, unit in enumerate(UNITS, 1))
    for group in ("ABC", "ABCDE", "ABCZ"):
        with pytest.raises(ValueError, match="invalid allocation"):
            contrast(frozenset(group), rows)
    for edit in (rows[1:], rows[1:2] + rows[1:], (("Z", 7, 1), *rows[1:])):
        with pytest.raises(ValueError, match="incomplete roster"):
            contrast(action, edit)
    with pytest.raises(ValueError, match="wrong endpoint"):
        contrast(action, (("A", 6, 1), *rows[1:]))
    assert contrast(action, rows) == -4


def test_assignment_and_contrast_stay_out_of_predictive_evidence() -> None:
    """Reject treatment fields at validated entry points and on readback."""
    plan, rows = assessment.example()
    result = assessment.compare(plan, rows)
    assert result.gain > 0 and not result.blockers
    for record, field, value in (
        (plan, "assignment", list("ABCD")),
        (rows[0], "treatment", True),
        (result, "treatment_effect", 2.0),
        (result, "treatment_effect", 0.0),
    ):
        payload = record.model_dump()
        assert field not in payload
        payload[field] = value
        with pytest.raises(ValidationError) as refused:
            type(record).model_validate(payload)
        assert [(e["loc"], e["type"]) for e in refused.value.errors()] == [
            ((field,), "extra_forbidden")
        ]
    assert assessment.inspect_report(plan, rows, result.digest()) == result


def test_sharp_null_reassigns_the_same_eight_observed_outcomes() -> None:
    observed = tuple((unit, 7, i) for i, unit in enumerate(UNITS, 1))
    estimate, tail = sharp_null(observed)
    assert estimate == 3 and tail == Fraction(4, 70)
    assert sharp_null(observed[::-1]) == (estimate, tail)
    assert sharp_null(tuple((unit, 7, 1) for unit in UNITS)) == (Fraction(0), Fraction(1))
    with pytest.raises(ValueError, match="incomplete"):
        sharp_null(observed[1:])
    with pytest.raises(ValueError, match="endpoint"):
        sharp_null(tuple((unit, 14, points) for unit, _, points in observed))
    with pytest.raises(ValueError, match="design"):
        sharp_null(observed, exchangeable=False)
    with pytest.raises(ValueError, match="design"):
        sharp_null(observed, looks=2)


def sharp_null(
    observed: tuple[Observation, ...], *, exchangeable: bool = True, looks: int = 1
) -> tuple[Fraction, Fraction]:
    """Uniform four-of-eight assignment, no interference and no effects on any unit."""
    if not exchangeable or looks != 1:
        raise ValueError("withhold for invalid design")
    estimate = contrast(frozenset("CFGH"), observed)
    distribution = Counter(contrast(frozenset(g), observed) for g in combinations(UNITS, 4))
    assert distribution.total() == 70
    exceed = sum(n for delta, n in distribution.items() if delta >= estimate)
    return estimate, Fraction(exceed, 70)
