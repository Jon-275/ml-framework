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
