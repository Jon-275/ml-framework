"""Small independent examples for the proposed consumer protocols."""

import csv
from datetime import datetime
from pathlib import Path
from statistics import mean

import pytest

CLOSE = Path(__file__).parent / "fixtures/budget-close.csv"
REVIEW = datetime.fromisoformat("2026-03-06T00:00:00Z")


def read_close() -> list[dict[str, str]]:
    """Read the synthetic consumer ledger without converting minor units to floats."""
    with CLOSE.open(encoding="utf-8") as source:
        return list(csv.DictReader(source))


def check_close(rows: list[dict[str, str]]) -> None:
    """Consumer rule for the synthetic two-period ledger. Keep it outside the engine."""
    from ml_contracts import canonical_digest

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
    roadmap = Path(__file__).resolve().parents[1] / "docs/roadmap"
    for name in ("pilots.md", "interfaces.md"):
        assert f"]({name})" in (roadmap / "README.md").read_text()
        assert (roadmap / name).is_file()


def test_minimal_budget_comparison() -> None:
    """Use only public engine and contract imports to compare the reconciled amounts."""
    from ml_contracts import canonical_digest
    from ml_framework.assessment import Member, Plan, Prediction, compare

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
    assert excluded == ("E9",)
    assert len(plan.population) == len(rows) == 8
    primary = verify_primary(plan, rows[::-1])
    assert primary.rows == primary.units == 8
    assert primary.reference_loss == 1 / 4
    assert primary.candidate_loss == 67 / 256
    assert primary.gain == -3 / 256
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
