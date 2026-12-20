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


@pytest.mark.parametrize(
    ("limit", "looks", "safe", "blocked"),
    [(0.0, 1, False, True), (0.75, 1, False, False), (0.0, 1, True, False), (0.0, 2, True, True)],
)
def test_frozen_group_limits(limit: float, looks: int, safe: bool, blocked: bool) -> None:
    from ml_delivery.brief import group_brief
    from ml_framework.group_assessment import GroupPolicy, review_groups

    plan, rows = group_case()
    policy = GroupPolicy(
        plan_digest=plan.digest(), independent=True, limits=(("small", limit), ("large", 0.0))
    )
    frozen = policy.digest()
    if safe:
        rows = tuple(row.model_copy(update={"candidate": row.actual}) for row in rows)
    expected = compare(plan, rows)
    review = review_groups(plan, rows, policy, frozen, expected.digest(), looks=looks)
    assert bool(review.blockers) == blocked
    assert review.report.assessment == expected
    assert ("Withhold" in group_brief(review)) == blocked
    assert "no activation authority" in group_brief(review)
    assert not hasattr(review, "activated")
    with pytest.raises(ValueError):
        review_groups(
            plan,
            rows,
            policy.model_copy(update={"independent": False}),
            frozen,
            expected.digest(),
            looks=1,
        )
    with pytest.raises(ValueError):
        review_groups(plan, rows, policy, frozen, "0" * 64, looks=1)


@pytest.mark.parametrize(("size", "overlap"), [(0, False), (4, False), (6, True)])
def test_group_limits_cannot_override_gaps(size: int, overlap: bool) -> None:
    from ml_framework.group_assessment import GroupPolicy, review_groups

    plan, rows = group_case(size, overlap)
    for limits in [
        (("small", 1.0), ("large", 1.0)),
        (("large", 1.0),),
        (("small", 1.0), ("small", 1.0)),
    ]:
        policy = GroupPolicy(plan_digest=plan.digest(), independent=True, limits=limits)
        result = compare(plan, rows)
        if len(dict(limits)) != 2:
            with pytest.raises(ValueError):
                review_groups(plan, rows, policy, policy.digest(), result.digest(), looks=1)
        else:
            assert review_groups(
                plan, rows, policy, policy.digest(), result.digest(), looks=1
            ).blockers


@pytest.mark.parametrize(("limit", "blocked"), [(0.0, True), (1.0, False)])
def test_large_shared_loss_cannot_hide_harm(limit: float, blocked: bool) -> None:
    """Subtract paired observations before rounding either displayed loss."""
    from ml_framework.group_assessment import GroupPolicy, review_groups

    plan, rows = example()
    members = tuple(
        m.model_copy(update={"group": "small" if i % 6 < 3 else "large"})
        for i, m in enumerate(plan.population)
    )
    plan = plan.model_copy(
        update={
            "population": members,
            "metric": "mae",
            "unit": "usd",
            "required_groups": ("small", "large"),
        }
    )
    rows = tuple(
        r.model_copy(
            update={
                "actual": 0.0,
                "candidate": 1e18 if i < 3 else 2.0 if i % 6 < 3 else 0.0,
                "reference": 1e18 if i < 3 else 0.0 if i % 6 < 3 else 100.0,
            }
        )
        for i, r in enumerate(rows)
    )
    policy = GroupPolicy(
        plan_digest=plan.digest(), independent=True, limits=(("small", limit), ("large", 0.0))
    )
    result = compare(plan, rows)
    assert not result.blockers
    review = review_groups(plan, rows, policy, policy.digest(), result.digest(), looks=1)
    assert review.report.groups[-1].gain == -1.0
    assert bool(review.blockers) == blocked


def test_exact_group_harm_before_display_rounding() -> None:
    """An exact loss of two sixths exceeds the nearest float below one third."""
    from math import nextafter

    from ml_framework.group_assessment import GroupPolicy, review_groups

    plan, rows = group_case()
    rows = tuple(
        row.model_copy(
            update={"reference": row.actual, "candidate": 1 - row.actual if i < 2 else row.actual}
        )
        if i < 6
        else row
        for i, row in enumerate(rows)
    )
    pin = compare(plan, rows).digest()
    for limit, blocked in ((1 / 3, True), (nextafter(1 / 3, 1.0), False)):
        policy = GroupPolicy(
            plan_digest=plan.digest(), independent=True, limits=(("small", limit), ("large", 0.0))
        )
        review = review_groups(plan, rows, policy, policy.digest(), pin, looks=1)
        assert ("small harm exceeds limit" in review.blockers) == blocked


@pytest.mark.parametrize("size", [4, 6])
@pytest.mark.parametrize("independent", [True, False])
def test_positive_aggregate_keeps_all_group_refusals(size: int, independent: bool) -> None:
    """Check harmed groups and unknown independence together, including a sparse group."""
    from ml_framework.group_assessment import GroupPolicy, review_groups
    from ml_framework.monitoring import Observation, Outcome, summarize

    plan, rows = group_case(size)
    policy = GroupPolicy(
        plan_digest=plan.digest(), independent=independent, limits=(("small", 0.0), ("large", 0.0))
    )
    pin = policy.digest()
    result = compare(plan, rows)
    report = review_groups(plan, rows, policy, pin, result.digest(), looks=1)
    expected = {"small harm exceeds limit"}
    if size < 5:
        expected.update(("insufficient group small", "small insufficient units"))
    if not independent:
        expected.update(("small independence unconfirmed", "large independence unconfirmed"))
    assert set(report.blockers) == expected
    assert result.lower_95 > 0 and result.gain == pytest.approx(0.25 - size / 60)
    assert report.report.groups[-1].gain == -0.75
    scores = tuple(
        Observation(key=r.key, scored_at=m.cutoff, score=r.candidate, mature_at=m.mature_at)
        for m, r in zip(plan.population, rows, strict=True)
    )
    labels = tuple(
        Outcome(key=r.key, scored_at=m.cutoff, actual=int(r.actual), recorded_at=m.mature_at)
        for m, r in zip(plan.population, rows, strict=True)
    )
    curve = summarize(scores, labels[::-1], as_of=plan.evaluation_time)
    assert curve.matched == curve.current == 60 and curve.missing == curve.immature == 0
    assert curve.brier == size / 60
    assert [band.matched for band in curve.bands] == [30, 0, 0, 0, 30]
    assert [band.observed_rate for band in curve.bands] == [
        size / 60,
        None,
        None,
        None,
        1 - size / 60,
    ]
