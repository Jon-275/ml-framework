"""Aggregate Brier gains can obscure concentrated losses."""

from datetime import timedelta
from statistics import fmean

import pytest
from ml_framework.assessment import Plan, Prediction, compare, example


def group_case(size: int = 6, overlap: bool = False) -> tuple[Plan, tuple[Prediction, ...]]:
    """Return one scored row per key. Optionally repeat one entity across groups."""
    plan, _ = example()
    members = []
    rows = []
    for i in range(60):
        key = f"row{i}"
        y = float(i % 2)
        members.append(
            plan.population[0].model_copy(
                update=dict(
                    key=key,
                    entity=f"unit{0 if overlap and i == size else i}",
                    group="small" if i < size else "large",
                    outcome_at=plan.population[0].outcome_at + timedelta(seconds=i),
                )
            )
        )
        rows.append(
            Prediction(key=key, actual=y, candidate=1 - y if i < size else y, reference=0.5)
        )
    return plan.model_copy(
        update=dict(
            population=tuple(members), required_groups=("small", "large"), min_group_units=5
        )
    ), tuple(rows)


@pytest.mark.parametrize("size", [0, 4, 6])
def test_legacy_group_counts_check_support_only(size: int) -> None:
    """Characterize the existing aggregate without using it to approve a decision."""
    plan, rows = group_case(size)
    report = compare(plan, rows)
    assert report.groups == (("large", 60 - size), ("small", size))
    if size < 5:
        assert report.blockers == ("insufficient group small",)
    else:
        gains = [(r.reference - r.actual) ** 2 - (r.candidate - r.actual) ** 2 for r in rows]
        assert report.gain == fmean(gains) == 0.15
        assert fmean(gains[:size]) == -0.75
        assert report.lower_95 > 0 and not report.blockers


def test_membership_counts_can_overlap() -> None:
    """One entity can supply observations to two groups."""
    report = compare(*group_case(overlap=True))
    assert report.units == 59
    assert sum(n for _, n in report.groups) == 60


@pytest.mark.parametrize(
    ("size", "overlap", "flags"),
    [
        (6, False, ()),
        (0, False, ("absent",)),
        (4, False, ("insufficient units",)),
        (6, True, ("overlapping units",)),
    ],
)
def test_group_reconciliation(size: int, overlap: bool, flags: tuple[str, ...]) -> None:
    """Reconcile paired labels and distinct units without modifying the legacy assessment."""
    from ml_framework.group_assessment import describe_groups

    plan, rows = group_case(size, overlap)
    report = describe_groups(plan, rows[::-1], independent=True)
    assert report.assessment == compare(plan, rows)
    assert report.units == 60 - int(overlap)
    assert report.overlapping_units == int(overlap)
    assert report.excluded_keys == ()
    large, small = report.groups
    assert small.reasons == flags
    assert small.units == size
    assert small.rows + large.rows == 60
    assert small.gain == (-0.75 if size else None)
    assert small.reference_loss == (0.25 if size else None)
    assert small.candidate_loss == (1.0 if size else None)
    assert large.gain == 0.25
    assert large.reasons == (("overlapping units",) if overlap else ())


def test_unavailable_support_and_incomplete_panels() -> None:
    """Report each missing key, including groups outside the minimum roster."""
    from ml_framework.group_assessment import describe_groups

    plan, rows = group_case()
    plan = plan.model_copy(update={"required_groups": ("small",)})
    report = describe_groups(plan, rows[1:])
    assert report.assessment is None and report.excluded_keys == ("row0",)
    large, small = report.groups
    assert small.rows == 5 and small.units == 5
    assert small.excluded_keys == ("row0",)
    assert "missing outcomes" in small.reasons
    assert all("independence unconfirmed" in g.reasons for g in report.groups)
    assert large.name == "large" and large.rows == 54
    with pytest.raises(ValueError):
        describe_groups(plan, rows + (rows[0],))
    with pytest.raises(ValueError):
        describe_groups(plan, (rows[0].model_copy(update={"candidate": 2.0}),))
    with pytest.raises(ValueError):
        describe_groups(plan, (rows[0].model_copy(update={"key": "new"}),))


def test_same_unit_is_weighted_once() -> None:
    from ml_framework.group_assessment import describe_groups

    plan, rows = group_case()
    more = plan.population[0].model_copy(
        update={"key": "extra", "outcome_at": plan.population[0].outcome_at + timedelta(seconds=77)}
    )
    report = describe_groups(
        plan.model_copy(update={"population": (*plan.population, more)}),
        (*rows, rows[0].model_copy(update={"key": "extra", "candidate": 0.0})),
        independent=True,
    )
    small = report.groups[-1]
    assert (small.rows, small.units, small.candidate_loss) == (7, 6, 5.5 / 6)
