"""Compare two synthetic estimates of monthly expenses in USD without a workspace."""

from datetime import UTC, datetime
from json import dumps

from ml_contracts import canonical_digest
from ml_framework.assessment import Member, Plan, Prediction, compare


def main() -> None:
    """Use one matched observation per independent business unit."""
    cutoff = datetime(2025, 1, 1, tzinfo=UTC)
    close = datetime(2025, 2, 1, tzinfo=UTC)
    review = datetime(2025, 2, 10, tzinfo=UTC)
    members = tuple(
        Member(
            key=f"jan{i}",
            entity=f"unit{i}",
            group="all",
            cutoff=cutoff,
            available=cutoff,
            outcome_at=close,
            mature_at=review,
        )
        for i in range(6)
    )
    plan = Plan(
        population=members,
        train_entities=("historical",),
        split="temporal",
        training_end=cutoff,
        evaluation_time=review,
        metric="mae",
        unit="usd",
        model_digest=canonical_digest("synthetic-budget-v2"),
        reference_digest=canonical_digest("synthetic-budget-v1"),
        snapshot_digest=canonical_digest("synthetic-january"),
        required_groups=("all",),
        min_units=10,
        min_rows=6,
        min_group_units=5,
        gain_required=1.0,
        seed=7,
    )
    rows = tuple(
        Prediction(key=member.key, actual=100.0 + i, candidate=102.0 + i, reference=105.0 + i)
        for i, member in enumerate(members)
    )
    result = compare(plan, rows)
    assert result.gain == 3.0 and result.blockers == ("insufficient independent units",)
    print(dumps(result.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
