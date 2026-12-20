"""Replicate the frozen 110-row study with exact arithmetic and independent counts."""

import csv
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean

import pytest
from ml_framework.assessment import compare
from ml_framework.group_assessment import GroupPolicy, describe_groups, review_groups
from ml_framework.resampling import ClusterPlan, Member, PairedLoss, cluster_interval
from scripts.check_repeated_measures import fixture


def test_replicate_estimates_and_counts() -> None:
    """Pair by identity, average in each entity and then compare weighting rules."""
    with (Path(__file__).parent / "fixtures/studies.csv").open() as stream:
        (design,) = [d for d in csv.DictReader(stream) if d["study"] == "statistics"]
    assert (design["unit"], design["weight"], design["looks"]) == ("USD", "equal entity", "1")
    plan, rows = fixture()
    keys = {m.key: m.entity for m in plan.population}
    assert len(keys) == len(plan.population) == len(rows) == len({row.key for row in rows}) == 110
    assert set(keys) == {r.key for r in rows}
    values: dict[str, list[Fraction]] = defaultdict(list)
    for row in reversed(rows):
        actual = Fraction(row.actual)
        values[keys[row.key]].append(
            abs(Fraction(row.reference) - actual) - abs(Fraction(row.candidate) - actual)
        )
    entity = [mean(v) for v in values.values()]
    pooled = [value for series in values.values() for value in series]
    assert mean(entity) == Fraction(-19, 11)
    assert mean(pooled) == Fraction(80, 110)
    for gains, counts in ((entity, (1, 0, 10)), (pooled, (100, 0, 10))):
        assert (
            sum(g > 0 for g in gains),
            gains.count(Fraction(0)),
            sum(g < 0 for g in gains),
        ) == counts
    report = describe_groups(plan, rows, independent=True)
    assert report.excluded_keys == () and not report.overlapping_units
    assert report.assessment and report.assessment.gain == pytest.approx(float(mean(entity)))
    assert "insufficient group absent" in report.assessment.blockers
    dropped = describe_groups(plan, rows[:-1])
    assert dropped.assessment is None and dropped.excluded_keys == ("k109",)


def test_replication_is_not_a_second_primary_look() -> None:
    """Withhold repeated looks and common shocks even when every row favors a candidate."""
    plan, rows = fixture()
    policy = GroupPolicy(
        plan_digest=plan.digest(), limits=(("all", 0.0), ("absent", 0.0)), independent=True
    )
    decision = review_groups(
        plan, rows, policy, policy.digest(), compare(plan, rows).digest(), looks=2
    )
    assert "multiple looks require a separate design" in decision.blockers
    roster = tuple(Member(str(i), str(i)) for i in range(60))
    pairs = tuple(PairedLoss(m, 1.0, 0.0) for m in roster)
    result = cluster_interval(ClusterPlan(roster, "entity", "common_shock", "usd", (7,)), pairs)
    assert result.matched == 60 and "unsupported dependence" in result.blockers
    assert result.lower_95 is None
