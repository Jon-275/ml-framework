"""Small independent examples for the consumer comparisons."""

import csv
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import mean

import pytest
from ml_contracts import canonical_digest
from ml_framework.assessment import Assessment, Member, Plan, Prediction, compare
from ml_framework.evidence import frozen_panel

CLOSE = Path(__file__).parent / "fixtures/budget-close.csv"
REVIEW = datetime.fromisoformat("2026-03-06T00:00:00Z")


def read_close() -> list[dict[str, str]]:
    """Read the synthetic consumer ledger without converting minor units to floats."""
    with CLOSE.open(encoding="utf-8") as source:
        return list(csv.DictReader(source))


def check_close(rows: list[dict[str, str]]) -> None:
    """Consumer rule for the synthetic two-period ledger. Keep it outside the engine."""
    revisions = {"2026-01": "jan-v1", "2026-02": "feb-v1"}
    expected = {(center, period) for center in ("east", "west") for period in revisions}
    if len(rows) != len(expected) or {(r["center"], r["period"]) for r in rows} != expected:
        raise ValueError("incomplete or repeated center and period")
    for row in rows:
        if (row["currency"], row["basis"]) != ("USD", "accrual"):
            raise ValueError("unexpected currency or reporting basis")
        period = datetime.fromisoformat(row["period"] + "-01T00:00:00Z")
        forecast = datetime.fromisoformat(row["forecast_at"])
        frozen = datetime.fromisoformat("2025-12-01T00:00:00Z")
        if datetime.fromisoformat(row["budget_at"]) != frozen:
            raise ValueError("unexpected budget date")
        if not all(
            row[name].isascii() and row[name].isdecimal()
            for name in ("budget", "forecast", "actual")
        ):
            raise ValueError("expected integer cents in the sample ledger")
        if not frozen <= forecast < period:
            raise ValueError("budget or forecast was not frozen before the period")
        if revisions.get(row["period"]) != row["revision"]:
            raise ValueError("unexpected close revision")
        if not period < datetime.fromisoformat(row["known_at"]) <= REVIEW:
            raise ValueError("close unavailable at review time")
    # Bind amounts and exact disclosure times independently of file ordering.
    retained = "36dba9873aeaa7f024c0fb9f7608d131457d463fe8786ae3e16c694743f54925"
    ordered = sorted(rows, key=lambda r: (r["period"], r["center"]))
    if canonical_digest([dict(row) for row in ordered]) != retained:
        raise ValueError("ledger differs from the retained first close")


@pytest.mark.parametrize("fault", ["missing", "duplicate", "currency", "basis", "late-forecast"])
def test_reject_unmatched_inputs(fault: str) -> None:
    rows = read_close()
    if fault == "missing":
        rows.pop()
    elif fault == "duplicate":
        rows[-1] = rows[0]
    elif fault == "late-forecast":
        rows[0]["forecast_at"] = rows[0]["known_at"]
    else:
        rows[0][fault] = "changed"
    with pytest.raises(ValueError):
        check_close(rows)


def test_reject_changed_budget_and_missing_actual() -> None:
    for field, value in (("budget_at", "2025-12-02T00:00:00Z"), ("actual", "")):
        rows = read_close()
        rows[0][field] = value
        with pytest.raises(ValueError):
            check_close(rows)


def test_reject_revised_close() -> None:
    rows = read_close()
    rows[0].update(revision="jan-v2", actual="10100", known_at="2026-03-09T12:00:00Z")
    with pytest.raises(ValueError, match="revision"):
        check_close(rows)
    rows[0]["revision"] = "jan-v1"
    with pytest.raises(ValueError, match="unavailable"):
        check_close(rows)


def test_close_reconciliation() -> None:
    rows = read_close()
    check_close(rows)
    for row in rows:
        expected = -300 if row["center"] == "east" else 200
        assert int(row["forecast"]) - int(row["actual"]) == expected
    assert sum(int(r["actual"]) for r in rows) == 50000
    assert sum(int(r["budget"]) for r in rows) == 52400
    assert sum(int(r["forecast"]) for r in rows) == 49800
    assert mean(abs(int(r["forecast"]) - int(r["actual"])) for r in rows) == 250
    assert mean(abs(int(r["budget"]) - int(r["actual"])) for r in rows) == 600


def test_reference_protocols_are_linked() -> None:
    guide = Path(__file__).resolve().parents[1] / "engineering/README.md"
    for name in ("compare", "decisions"):
        assert f"](../docs/{name}.md)" in guide.read_text()
        assert (guide.parents[1] / f"docs/{name}.md").is_file()


def test_minimal_budget_comparison() -> None:
    """Use only public engine and contract imports to compare the reconciled amounts."""
    rows = read_close()
    check_close(rows)
    members = tuple(
        Member(
            key=f"{row['center']}-{row['period']}",
            entity=row["center"],
            group="all",
            cutoff=datetime.fromisoformat(row["forecast_at"]),
            available=datetime.fromisoformat(row["budget_at"]),
            outcome_at=datetime.fromisoformat(row["period"] + "-01T00:00:00Z"),
            mature_at=datetime.fromisoformat(row["known_at"]),
        )
        for row in rows
    )
    plan = Plan(
        population=members,
        train_entities=("prior",),
        evaluation_time=REVIEW,
        split="temporal",
        training_end=datetime.fromisoformat("2025-12-01T00:00:00Z"),
        metric="mae",
        unit="usd-cent",
        model_digest=canonical_digest("forecast"),
        reference_digest=canonical_digest("budget"),
        snapshot_digest=canonical_digest([dict(row) for row in rows]),
        required_groups=("all",),
        min_units=10,
        min_rows=4,
        min_group_units=2,
        gain_required=0.0,
        seed=7,
    )
    panel = tuple(
        Prediction(
            key=member.key,
            actual=float(row["actual"]),
            candidate=float(row["forecast"]),
            reference=float(row["budget"]),
        )
        for member, row in zip(members, rows, strict=True)
    )
    result = compare(plan, panel)
    assert (result.rows, result.units) == (4, 2)
    assert (result.candidate_loss, result.reference_loss, result.gain) == (250, 600, 350)
    assert result.lower_95 == 300
    assert result.blockers == ("insufficient independent units",)
    from ml_framework.group_assessment import GroupPolicy, review_groups

    policy = GroupPolicy(plan_digest=plan.digest(), limits=(("all", 0.0),), independent=False)
    review = review_groups(plan, panel[::-1], policy, policy.digest(), result.digest(), looks=1)
    assert review.report.assessment == result
    assert review.blockers == ("insufficient independent units", "all independence unconfirmed")
    check_close(rows[::-1])


@pytest.mark.parametrize(
    "field,value",
    [
        ("known_at", "2026-01-02T12:00:00Z"),
        ("known_at", "2026-02-06T12:00:00Z"),
        ("forecast_at", "2025-12-30T12:00:00Z"),
        ("actual", "10100"),
        ("budget", "10700"),
        ("forecast", "9750"),
    ],
)
def test_unchanged_revision_cannot_mask_new_inputs(field: str, value: str) -> None:
    """Even plausible in-window substitutions must fail the retained first-close check."""
    rows = read_close()
    rows[0][field] = value
    with pytest.raises(ValueError, match="first close"):
        check_close(rows)


def test_direction_can_disagree_with_mean_on_mature_pairs() -> None:
    """Use the predeclared 30-day Brier comparison, with all other errors descriptive."""
    plan, rows, excluded = mature_classification()
    assert excluded == ("e9",)
    assert len(plan.population) == len(rows) == 8
    primary = verify_primary(plan, rows[::-1])
    assert primary.rows == primary.units == 8
    assert primary.reference_loss == 1 / 4
    assert primary.candidate_loss == 67 / 256
    assert primary.gain == -3 / 256
    # Hand losses in 64ths, one draw per whole entity. Independently sort the
    # integer totals and use the lower order statistic at five percent.
    import numpy as np

    gains = (7, 7, 7, 7, 7, 7, 0, -48)
    draws = np.random.default_rng(37).integers(8, size=(1000, 8))
    totals = sorted(sum(gains[i] for i in draw) for draw in draws)
    assert primary.lower_95 == Fraction(totals[49], 8 * 64) == -109 / 512
    assert "gain not established" in primary.blockers
    assert directions(plan, rows, independent=True) == (6, 1, 1, Fraction(1, 16))
    assert directions(plan, rows, independent=False) == (6, 1, 1, None)
    assert directions(
        plan, tuple(r.model_copy(update={"candidate": r.reference}) for r in rows), independent=True
    ) == (0, 0, 8, None)


def test_refuse_post_hoc_endpoint_and_denominator_changes() -> None:
    plan, rows, _ = mature_classification()
    original = verify_primary(plan, rows)
    for endpoint in (("mae", "entity"), ("brier", "row"), ("sign", "entity")):
        with pytest.raises(ValueError, match="one primary"):
            verify_primary(plan, rows, endpoint)
    with pytest.raises(ValueError, match="exactly once"):
        verify_primary(plan, rows[:-1])
    assert verify_primary(plan, rows) == original


TICKETS = {f"e{i}": n for i, n in enumerate((3, 1, 2, 1, 4, 2, 3, 4, 4), 1)}


def mature_classification() -> tuple[Plan, tuple[Prediction, ...], tuple[str, ...]]:
    """Predict a new escalation within 30 days using scores frozen at issue, in eighths."""
    t = datetime(2026, 1, 5, tzinfo=UTC)
    review = t + timedelta(days=31)
    scores = (5, 3, 5, 3, 5, 3, 4, 8, 6)
    ids = tuple(f"e{i}" for i in range(1, 10))
    known = {key: review for key in ids}
    known["e9"] += timedelta(microseconds=1)
    members = tuple(
        Member(
            key=k,
            entity=k,
            group="all",
            available=t,
            cutoff=t,
            outcome_at=t + timedelta(days=30),
            mature_at=known[k],
        )
        for k in ids
        if known[k] <= review
    )
    plan = Plan(
        population=members,
        train_entities=("earlier",),
        evaluation_time=review,
        training_end=t - timedelta(days=1),
        split="entity",
        metric="brier",
        unit="probability",
        model_digest=canonical_digest(list(scores)),
        reference_digest=canonical_digest(0.5),
        snapshot_digest=canonical_digest(
            [list(ids), list(TICKETS.values()), [known[k].isoformat() for k in ids]]
        ),
        required_groups=("all",),
        min_units=8,
        min_rows=8,
        min_group_units=8,
        gain_required=0.0,
        seed=37,
    )
    labels = dict(zip(ids[:8], (1, 0, 1, 0, 1, 0, 1, 0), strict=True))
    rows = tuple(
        Prediction(key=k, actual=float(labels[k]), candidate=score / 8, reference=0.5)
        for k, score in zip(ids, scores, strict=True)
        if known[k] <= review
    )
    return plan, rows, tuple(k for k in ids if known[k] > review)


def verify_primary(
    plan: Plan, rows: tuple[Prediction, ...], endpoint: tuple[str, str] = ("brier", "entity")
) -> Assessment:
    """Use retained identities, including for a proposed change after observing losses."""
    ordered = frozen_panel(
        plan,
        rows,
        expected_plan="a62cf474740b6a0b625739b56769f162dab031a55ace506a8d85af209237cc09",
        expected_panel="d69689ad1741783b3f982b019770e64d791afd7c036102702e1e558255550618",
        primary_endpoints=(endpoint,),
    )
    return compare(plan, ordered)


def directions(
    plan: Plan, rows: tuple[Prediction, ...], *, independent: bool
) -> tuple[int, int, int, Fraction | None]:
    """Count exact loss ties and enumerate fair signs only for independent untied units."""
    if len({m.entity for m in plan.population}) != len(rows) or {r.key for r in rows} != {
        m.key for m in plan.population
    }:
        raise ValueError("require one matched pair per unit")
    gains = [
        (Fraction(r.reference) - Fraction(r.actual)) ** 2
        - (Fraction(r.candidate) - Fraction(r.actual)) ** 2
        for r in rows
    ]
    wins = sum(x > 0 for x in gains)
    losses = sum(x < 0 for x in gains)
    n = wins + losses
    tail = None
    if independent and n:
        patterns = product((0, 1), repeat=n)
        tail = Fraction(sum(sum(bits) >= wins for bits in patterns), 2**n)
    return wins, losses, gains.count(Fraction(0)), tail


def test_operational_rule_and_missing_pair_are_separate_from_the_primary() -> None:
    from ml_framework.group_assessment import describe_groups

    plan, rows, _ = mature_classification()
    rule = plan.model_copy(update={"reference_digest": canonical_digest("three-open-tickets")})
    secondary = tuple(r.model_copy(update={"reference": float(TICKETS[r.key] >= 3)}) for r in rows)
    result = compare(rule, secondary)
    assert result.reference_loss == Fraction(2, 8)
    # Equal baseline losses conceal very different patterns of wins and losses.
    assert directions(rule, secondary, independent=False) == (1, 6, 1, None)
    primary = verify_primary(plan, rows)
    assert result.candidate_loss == primary.candidate_loss
    assert result.panel_digest != primary.panel_digest
    with pytest.raises(ValueError, match="frozen plan"):
        verify_primary(rule, secondary)
    failed = describe_groups(plan, rows[1:])
    assert failed.assessment is None and failed.excluded_keys == ("e1",)
    assert failed.units == 7 and "independence unconfirmed" in failed.groups[0].reasons
    with pytest.raises(ValueError, match="matched pair"):
        directions(plan, rows[1:], independent=True)
    with pytest.raises(ValueError, match="immature"):
        compare(
            plan.model_copy(
                update={"evaluation_time": plan.evaluation_time - timedelta(microseconds=1)}
            ),
            rows,
        )


def test_median_regression_errors_and_exposure_are_descriptive() -> None:
    """Compare backlog age on day 30 with a historical median, then weight by users."""
    from statistics import median

    population, _, _ = mature_classification()
    training = (31, 35, 40, 43, 49)
    prior = float(median(training))
    estimate = (36, 40, 42, 46, 49, 38, 44, 52)
    units = (1, 1, 1, 1, 1, 1, 1, 12)
    plan = population.model_copy(
        update={
            "metric": "mae",
            "unit": "days",
            "model_digest": canonical_digest(list(estimate)),
            "reference_digest": canonical_digest(list(training)),
            "snapshot_digest": canonical_digest([population.snapshot_digest, list(units)]),
        }
    )
    actual = (34, 39, 43, 47, 50, 37, 45, 41)
    panel = tuple(
        Prediction(key=m.key, actual=float(y), candidate=float(x), reference=prior)
        for m, y, x in zip(plan.population, actual, estimate, strict=True)
    )
    result = compare(plan, panel)
    assert prior == 40 and result.gain == Fraction(17, 8)
    for predictions, loss, bias, weighted in (
        (estimate, result.candidate_loss, 11, 140),
        ((40,) * 8, result.reference_loss, -16, 47),
    ):
        errors = [x - y for x, y in zip(predictions, actual, strict=True)]
        assert mean(errors) == Fraction(bias, 8)
        assert loss == Fraction(sum(map(abs, errors)), 8)
        sensitivity = sum(abs(e) * u for e, u in zip(errors, units, strict=True))
        assert Fraction(sensitivity, sum(units)) == Fraction(weighted, 19)
