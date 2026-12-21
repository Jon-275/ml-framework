"""Check the paired sign examples by enumerating every equally likely null outcome."""

from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest

GUIDE = Path(__file__).resolve().parents[1] / "engineering/inference.md"


@pytest.mark.parametrize(
    ("case", "candidate", "endpoints"),
    [
        ("Wins", (0,) * 7 + (11,), 1),
        ("One tie", (0,) * 6 + (1, 11), 1),
        ("Balanced", (0,) * 4 + (2,) * 4, 1),
        ("All ties", (1,) * 8, 1),
        ("Family", (0,) * 7 + (11,), 2),
    ],
)
def test_hand_calculation(case: str, candidate: tuple[int, ...], endpoints: int) -> None:
    """Compare the published counts, upper tail and decision with a separate enumeration."""
    baseline = (1,) * 8
    gains = [a - b for a, b in zip(baseline, candidate, strict=True)]
    wins = sum(g > 0 for g in gains)
    losses = sum(g < 0 for g in gains)
    ties = gains.count(0)
    assert wins + losses + ties == len(baseline)
    if case == "Wins":
        assert Fraction(sum(gains), len(gains)) == Fraction(-3, 8)

    tail = "Withheld"
    decision = "Descriptive only"
    if endpoints == 1 and wins + losses:
        outcomes = list(product((0, 1), repeat=wins + losses))
        p = Fraction(sum(sum(signs) >= wins for signs in outcomes), len(outcomes))
        tail = str(p)
        decision = "Reject" if p <= Fraction(1, 20) else "Do not reject"

    rows = [line for line in GUIDE.read_text().splitlines() if line.startswith(f"| {case} |")]
    assert rows == [f"| {case} | {endpoints} | {wins} | {losses} | {ties} | {tail} | {decision} |"]


def test_review_routes() -> None:
    """Keep the decision reachable from both entry points."""
    for name in ("README.md", "experiments.md"):
        assert "](inference.md)" in GUIDE.with_name(name).read_text()


def test_forecast_rates_keep_both_denominators_and_unknowns() -> None:
    """Invalid and withheld observations cannot inflate power or hide an empty denominator."""
    from scripts.check_forecast_support import Trial, rates, wilson

    good = Trial("recommend", True, 24, False, 1000, 0.0, ())
    skipped = Trial("withheld", True, 3, True, 1000, 0.0, ("insufficient independent series",))
    invalid = Trial("invalid", False, 0, False, 0, 0.0, ("ValueError",))
    result = rates([good, skipped, invalid])
    assert result["supported"] == result["recommended"] == result["invalid"] == 1
    assert result["legacy_eligible"] == 2 and result["withheld"] == 1
    assert result["all_rate"] == wilson(1, 3)
    assert result["supported_rate"] == wilson(1, 1)
    assert rates([skipped])["supported_rate"] is None
    assert wilson(0, 0) is None
    assert wilson(0, 1000) == pytest.approx((0, 0, 0.00382675849))
    assert wilson(500, 1000) == pytest.approx((0.5, 0.4690696004, 0.5309303996))
    with pytest.raises(ValueError):
        wilson(4, 3)


def test_forecast_acceptance_does_not_reward_blanket_withholding() -> None:
    """A positive control must clear both the support and power thresholds."""
    from scripts.check_forecast_support import Trial, accepted

    withheld = Trial("withheld", True, 24, True, 1000, 0.0, ("unsupported dependence",))
    good = Trial("recommend", True, 24, True, 1000, 0.0, ())
    assert not accepted("useful", [withheld] * 1000)
    assert not accepted("useful", [good] * 999)
    assert accepted("useful", [good] * 1000)
    assert accepted("shock", [withheld] * 1000)
    assert not accepted("overlap", [withheld] * 1000)


def test_frozen_forecast_scenarios_on_disjoint_test_seeds() -> None:
    """Exercise the actual decisions and reasons without consuming a registered draw."""
    from scripts.check_forecast_support import CASES, trial

    assert [case.name for case in CASES] == [
        "null",
        "useful",
        "adverse",
        "shock",
        "overlap",
        "sparse",
        "mixed",
        "floor",
    ]
    for index, case in enumerate(CASES):
        result = trial(index, 10_000)
        assert result.draws == 1000 and result.error <= 1e-12
        if case.name in ("shock", "overlap", "sparse") or result.series == 3:
            assert result.status == "withheld"
        else:
            assert result.status in ("retain", "recommend")


def test_registered_forecast_outcomes_and_denominators() -> None:
    """Check the stored aggregate independently of the trial runner."""
    import json

    path = GUIDE.parents[1] / "examples/fixtures/measurements/forecast-trials.jsonl"
    start, *rows, end = [json.loads(line) for line in path.read_text().splitlines()]
    assert start["seed"] == 270902 and start["repetitions"] == start["draws"] == 1000
    assert end == {"event": "complete", "passed": True}
    assert [r["legacy_eligible"] for r in rows] == [8, 967, 0, 444, 8, 141, 69, 68]
    assert [r["recommended"] for r in rows] == [8, 967, 0, 0, 0, 0, 4, 68]
    assert [r["supported"] for r in rows] == [1000, 1000, 1000, 0, 0, 0, 511, 1000]
    for r in rows:
        assert r["passed"] and r["supported"] + r["withheld"] == 1000
        assert r["invalid"] == r["excluded_draws"] == r["unverified_draws"] == 0
        assert r["usable_draws"] == r["requested_draws"] == 1000000
        assert r["all_rate"][0] == r["recommended"] / 1000
        if r["supported"]:
            assert r["supported_rate"][0] == r["recommended"] / r["supported"]
        else:
            assert r["supported_rate"] is None


def test_unequal_history_uses_one_spent_audit_cohort(tmp_path: Path) -> None:
    """Neither a favorable weighting nor a changed reference can replace a failed audit."""
    from ml_delivery import assessment as audit
    from ml_framework.evidence import frozen_panel
    from scripts import check_repeated_measures as study

    plan, rows = study.fixture()
    plan_id = audit.freeze(tmp_path, plan)
    assert plan_id == study.PLAN
    for proposed in ((("mae", "row"),), (("mae", "entity"), ("mae", "row"))):
        with pytest.raises(ValueError, match="one primary"):
            frozen_panel(
                plan,
                rows,
                expected_plan=study.PLAN,
                expected_panel=study.PANEL,
                primary_endpoints=proposed,
            )
    ordered = frozen_panel(
        plan,
        rows[::-1],
        expected_plan=study.PLAN,
        expected_panel=study.PANEL,
        primary_endpoints=(("mae", "entity"),),
    )
    result = audit.evaluate(tmp_path, plan_id, ordered)
    assert result.panel_digest == study.PANEL
    assert result.blockers == ("insufficient group absent", "gain not established")
    assert result.rows == len(plan.population) == 110 and result.units == 11
    assert result.groups == (("absent", 0), ("all", 11))
    row = study.promotion(plan, ordered)
    assert result.gain == pytest.approx(-19 / 11, abs=1e-12)
    assert row.gain == pytest.approx(80 / 110, abs=1e-12)
    assert result.lower_95 == row.lower_bound == -2

    changed = audit.freeze(tmp_path, plan.model_copy(update={"reference_digest": "e" * 64}))
    assert changed != plan_id
    for identity in (plan_id, changed):
        with pytest.raises(ValueError, match="already consumed"):
            audit.evaluate(tmp_path, identity, rows)
    assert audit.recover(tmp_path, plan_id) == result
    summary = f"| {result.rows} | {result.units} | −19/11 | +80/110 | −2 | Withheld |"
    assert summary in GUIDE.read_text().splitlines()
