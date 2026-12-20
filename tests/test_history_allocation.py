"""Later reports cannot become inputs to earlier ownership changes."""

from datetime import timedelta

import pytest
from examples.allocation.history import Forecast, Outcome, freeze, review
from tests.test_joint_allocation import scenario
from tests.test_scope_allocation import NOW

DAY = timedelta(days=1)
SCORES = tuple(
    Forecast(key=k, available=NOW, reference_bp=p, candidate_bp=q, potential=v)
    for k, p, q, v in (
        ("A", 8000, 2000, 9),
        ("B", 7000, 8000, 7),
        ("C", 2000, 9000, 1),
        ("D", 1000, None, 3),
    )
)
LABELS = tuple(Outcome(key=k, event=k == "C", reported=NOW + 30 * DAY) for k in "ABCD")


def test_later_closure_cannot_change_plan() -> None:
    s = scenario("S04")
    first = freeze(s, SCORES, slots=2)
    later = SCORES[0].model_copy(
        update={"available": NOW + DAY, "candidate_bp": 0, "potential": 100}
    )
    replay = freeze(s, (*SCORES[::-1], later), slots=2)
    assert first == replay
    assert first.reference == ("A", "B") and first.candidate == ("C", "B")
    assert first.changed == ("C", "D")
    early = review(first, LABELS, NOW + 29 * DAY)
    final = review(first, LABELS, NOW + 30 * DAY)
    assert early["selection"] is None and early["withheld"] == 3
    assert final["selection"]["overlap"] == 1
    assert final["selection"]["candidate"]["hits"] == 1
    assert final["selection"]["reference"]["hits"] == 0
    assert final["unscored"] == 1 and not final["authorized"]
    revised = LABELS[0].model_copy(update={"reported": NOW + 31 * DAY, "event": True})
    assert review(replay, (*LABELS, revised), NOW + 30 * DAY) == final
    assert review(replay, (*LABELS, revised), NOW + 31 * DAY)["selection"]["reference"]["hits"] == 1


def test_probability_changes_at_equal_rank() -> None:
    s = scenario("S04")
    first = freeze(s, SCORES, slots=2)
    changed = SCORES[0].model_copy(update={"candidate_bp": 4000})
    other = freeze(s, (changed, *SCORES[1:]), slots=2)
    assert first.candidate == other.candidate and first.owners == other.owners
    old = review(first, LABELS, NOW + 30 * DAY)
    new = review(other, LABELS, NOW + 30 * DAY)
    assert old["selection"]["candidate"]["brier"] != new["selection"]["candidate"]["brier"]
    for bad in (SCORES[1:], (*SCORES, SCORES[0])):
        with pytest.raises(ValueError):
            freeze(s, bad, slots=2)


def test_unobserved_outcomes_and_unavailable_seller() -> None:
    from examples.allocation.rebalance import perturb

    s = scenario("S04")
    inactive = perturb(
        s,
        "vacancy",
        eligible={"Y": False},
        control=s.part.control.model_copy(update={"capacity": 120, "scenario": "vacancy"}),
    )
    frozen = freeze(inactive, SCORES, slots=2)
    assert frozen.inactive_sellers == ("Y",) and len(frozen.unresolved) == 2
    missing = review(frozen, LABELS[1:], NOW + 40 * DAY)
    assert missing["selection"] is None and missing["withheld"] == 1
    with pytest.raises(ValueError):
        review(frozen, (*LABELS, LABELS[1]), NOW + 40 * DAY)


def test_unscored_account_needs_no_outcome_and_stays_in_denominator() -> None:
    frozen = freeze(scenario("S04"), SCORES, slots=2)
    result = review(frozen, LABELS[:-1], NOW + 30 * DAY)
    assert result["eligible"] == 4 and result["scored"] == 3
    assert result["withheld"] == 0 and result["unscored"] == 1
    assert result == review(frozen, LABELS, NOW + 30 * DAY)
    totals = result["selection"]["segments"]
    for name, count in result["segments"].items():
        assert totals[name]["unscored"] + totals[name]["scored"] == count
