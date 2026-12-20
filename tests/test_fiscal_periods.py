"""Reconcile the synthetic M26 ledger and test fiscal selection without publishing a model."""

import csv
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from ml_framework.fiscal_periods import (
    Amount,
    Close,
    CloseHistory,
    FiscalCalendar,
    Period,
    Unit,
    forecast_targets,
    history_at,
    review_at,
)

JAN = datetime(2026, 1, 1, tzinfo=UTC)
FEB = datetime(2026, 2, 1, tzinfo=UTC)
MAR = datetime(2026, 3, 1, tzinfo=UTC)
FIRST = FEB + timedelta(days=4, hours=12)
REVIEW = MAR + timedelta(days=5)
CHANGE = MAR + timedelta(days=8, hours=12)
TICK = timedelta(microseconds=1)
UNIT = Unit(currency="USD", basis="accrual", minor_per_major=100)
PERIODS = ("2026-01", "2026-02")
PINS = ("jan-v1", "feb-v1")
CALENDAR = FiscalCalendar(
    periods=(
        Period(label=PERIODS[0], start=JAN, end=FEB),
        Period(label=PERIODS[1], start=FEB, end=MAR),
    ),
    series=("east", "west"),
    unit=UNIT,
)
CSV = Path(__file__).parent / "fixtures/budget-close.csv"


def ledger() -> list[dict[str, str]]:
    with CSV.open(encoding="utf-8") as source:
        return list(csv.DictReader(source))


def fixture() -> CloseHistory:
    """Treat the first availability as the signing instant for this example only."""
    rows = ledger()
    closes = []
    for period in PERIODS:
        group = [r for r in rows if r["period"] == period]
        assert {(r["currency"], r["basis"]) for r in group} == {("USD", "accrual")}
        ((revision, known),) = {
            (r["revision"], datetime.fromisoformat(r["known_at"])) for r in group
        }
        closes.append(
            Close(
                period=period,
                revision=revision,
                signed_at=known,
                known_at=known,
                unit=UNIT,
                amounts=tuple(Amount(series=r["center"], value=int(r["actual"])) for r in group),
            )
        )
    return CloseHistory(source_revision="original", closes=tuple(closes))


def correction() -> Close:
    return Close(
        period=PERIODS[0],
        revision="jan-v2",
        signed_at=CHANGE,
        known_at=CHANGE,
        unit=UNIT,
        amounts=(Amount(series="west", value=12000), Amount(series="east", value=10100)),
    )


def test_pinned_close_matches_the_ledger() -> None:
    history = fixture()
    for period in PERIODS:
        (origin,) = {
            datetime.fromisoformat(r["forecast_at"]) for r in ledger() if r["period"] == period
        }
        assert datetime(2025, 12, 1, tzinfo=UTC) <= origin
        assert forecast_targets(CALENDAR, issued_at=origin, first=period, horizon=1) == (period,)
        with pytest.raises(ValueError, match="unavailable"):
            history_at(CALENDAR, history, periods=PERIODS[:1], origin=origin)
    with pytest.raises(ValueError, match="unavailable"):
        review_at(
            CALENDAR,
            history,
            periods=PERIODS,
            revisions=PINS,
            cutoff=history.closes[1].known_at - TICK,
        )
    result = review_at(CALENDAR, history, periods=PERIODS, revisions=PINS, cutoff=REVIEW)
    assert [sum(a.value for a in c.amounts) for c in result.closes] == [22000, 28000]
    actual = {(c.period, a.series): a.value for c in result.closes for a in c.amounts}
    assert len(actual) == 4 and sum(actual.values()) == 50000
    for field, total, signed, mae in [("budget", 52400, 2400, 600), ("forecast", 49800, -200, 250)]:
        rows = ledger()
        errors = [int(r[field]) - actual[(r["period"], r["center"])] for r in rows]
        assert sum(int(r[field]) for r in rows) == total
        assert sum(errors) == signed and Fraction(sum(map(abs, errors)), len(errors)) == mae


@given(
    st.lists(
        st.sampled_from([FIRST - TICK, FIRST, REVIEW, CHANGE - TICK, CHANGE]),
        min_size=1,
        max_size=9,
    ),
    st.permutations((0, 1, 2)),
)
def test_history_is_independent_of_order_and_prior_queries(
    cutoffs: list[datetime], order: list[int]
) -> None:
    versions = (*fixture().closes, correction())
    history = CloseHistory(source_revision="revised", closes=tuple(versions[i] for i in order))
    for cutoff in cutoffs:
        if cutoff < FIRST:
            with pytest.raises(ValueError, match="unavailable"):
                history_at(CALENDAR, history, periods=PERIODS[:1], origin=cutoff)
        else:
            result = history_at(CALENDAR, history, periods=PERIODS[:1], origin=cutoff)
            assert result.closes[0].revision == ("jan-v1" if cutoff < CHANGE else "jan-v2")
    before = review_at(CALENDAR, fixture(), periods=PERIODS, revisions=PINS, cutoff=REVIEW)
    replay = review_at(CALENDAR, history, periods=PERIODS, revisions=PINS, cutoff=REVIEW)
    assert replay.source_digest != before.source_digest
    assert replay.selection_digest == before.selection_digest
    assert replay.closes == before.closes
    restored = history_at(CALENDAR, history, periods=PERIODS, origin=REVIEW)
    assert restored.closes == before.closes


def test_new_review_requires_an_explicit_revision() -> None:
    january, february = fixture().closes
    new = correction()
    revised = CloseHistory(source_revision="separate", closes=(new, february, january))
    assert review_at(CALENDAR, revised, periods=PERIODS, revisions=PINS, cutoff=CHANGE).closes == (
        january,
        february,
    )
    with pytest.raises(ValueError, match="unavailable"):
        review_at(
            CALENDAR, revised, periods=PERIODS, revisions=("jan-v2", "feb-v1"), cutoff=CHANGE - TICK
        )
    result = review_at(
        CALENDAR, revised, periods=PERIODS, revisions=("jan-v2", "feb-v1"), cutoff=CHANGE
    )
    actual = {(c.period, a.series): a.value for c in result.closes for a in c.amounts}
    assert sum(actual.values()) == 50100
    for field, mae in (("budget", 575), ("forecast", 275)):
        errors = [abs(int(r[field]) - actual[(r["period"], r["center"])]) for r in ledger()]
        assert sum(errors) == 4 * mae
    with pytest.raises(ValueError, match="missing"):
        review_at(
            CALENDAR,
            CloseHistory(source_revision="lost", closes=(new, february)),
            periods=PERIODS,
            revisions=PINS,
            cutoff=CHANGE,
        )


def test_irregular_periods_and_origin_boundaries() -> None:
    labels = ("P10", "P2", "extra")
    calendar = FiscalCalendar(
        series=("a",),
        unit=UNIT,
        periods=tuple(
            Period(label=label, start=JAN + timedelta(weeks=a), end=JAN + timedelta(weeks=b))
            for label, a, b in zip(labels, [0, 4, 8], [4, 8, 13], strict=True)
        ),
    )
    assert forecast_targets(calendar, issued_at=JAN - TICK, first="P10", horizon=3) == labels
    with pytest.raises(ValueError):
        forecast_targets(calendar, issued_at=JAN, first="P10", horizon=1)
    with pytest.raises(ValueError):
        forecast_targets(calendar, issued_at=JAN - TICK, first="P10", horizon=4)
    with pytest.raises(ValueError, match="contiguous"):
        history_at(
            calendar,
            CloseHistory(source_revision="empty", closes=()),
            periods=("P10", "extra"),
            origin=REVIEW,
        )
    with pytest.raises(ValueError):
        FiscalCalendar(series=("a",), unit=UNIT, periods=calendar.periods[::2])


def test_inclusive_availability_is_distinct_from_signing() -> None:
    original = fixture().closes[0]
    late = original.model_copy(update={"known_at": FIRST + TICK})
    source = CloseHistory(source_revision="late", closes=(late,))
    with pytest.raises(ValueError, match="unavailable"):
        history_at(CALENDAR, source, periods=PERIODS[:1], origin=FIRST)
    at = FIRST + TICK
    result = history_at(CALENDAR, source, periods=PERIODS[:1], origin=at)
    assert result.closes == (late,)
    offset = datetime.fromisoformat("2026-02-05T04:00:00.000001-08:00")
    assert history_at(CALENDAR, source, periods=PERIODS[:1], origin=offset) == result
    with pytest.raises(ValueError):
        history_at(CALENDAR, source, periods=PERIODS[:1], origin=FIRST.replace(tzinfo=None))


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "partial",
        "repeated",
        "currency",
        "basis",
        "scale",
        "ambiguous",
        "duplicate",
        "early",
        "unknown",
    ],
)
def test_no_partial_or_ambiguous_result(fault: str) -> None:
    original = fixture()
    january, february = original.closes
    changed = correction()
    with pytest.raises(ValueError) as error:
        if fault in ("currency", "basis", "scale"):
            unit = UNIT.model_copy(
                update={"minor_per_major": 10}
                if fault == "scale"
                else {fault: "EUR" if fault == "currency" else "PRIVATE"}
            )
            january = january.model_copy(update={"unit": unit})
        if fault == "partial":
            changed = changed.model_copy(update={"amounts": changed.amounts[:1]})
        if fault == "repeated":
            changed = changed.model_copy(update={"amounts": changed.amounts[:1] * 2})
        if fault == "ambiguous":
            changed = changed.model_copy(update={"signed_at": FIRST, "known_at": FIRST})
        if fault == "duplicate":
            changed = changed.model_copy(update={"revision": january.revision})
        if fault == "early":
            january = january.model_copy(update={"signed_at": FEB - TICK})
        if fault == "unknown":
            changed = changed.model_copy(update={"period": "PRIVATE"})
        closes = (january, changed) if fault == "missing" else (january, february, changed)
        broken = original.model_copy(update={"closes": closes})
        history_at(CALENDAR, broken, periods=PERIODS, origin=CHANGE)
    assert "PRIVATE" not in str(error.value)
    assert history_at(CALENDAR, original, periods=PERIODS, origin=CHANGE).closes == original.closes


def test_amounts_remain_exact_and_private() -> None:
    jan = fixture().closes[0]
    big = 2**53 + 1
    amounts = (Amount(series="east", value=big), Amount(series="west", value=0))

    def select(values: tuple[Amount, ...]) -> CloseHistory:
        return CloseHistory(
            source_revision="PRIVATE", closes=(jan.model_copy(update={"amounts": values}),)
        )

    source = select(amounts)
    result = history_at(CALENDAR, source, periods=PERIODS[:1], origin=FIRST)
    assert result.closes[0].amounts == amounts
    assert "PRIVATE" not in repr(source) and str(big) not in repr(result)
    assert sum(abs(1 - a.value) for a in amounts) == big
    ratios = [Fraction(1 - a.value, a.value) if a.value else None for a in amounts]
    assert ratios == [Fraction(1 - big, big), None] and ratios.count(None) == 1
    swapped = select((Amount(series="east", value=0), Amount(series="west", value=big)))
    other = history_at(CALENDAR, swapped, periods=PERIODS[:1], origin=FIRST)
    assert (
        result.selection_digest != other.selection_digest
        and result.source_digest != other.source_digest
    )
    for invalid in [True, None, 2.5, "PRIVATE"]:
        with pytest.raises(ValueError) as error:
            select((amounts[0].model_copy(update={"value": invalid}), amounts[1]))
        assert "PRIVATE" not in str(error.value)


def test_forward_and_reversed_sources_have_the_same_identity() -> None:
    history = fixture()
    reordered = CloseHistory(
        source_revision=history.source_revision,
        closes=tuple(
            close.model_copy(update={"amounts": close.amounts[::-1]})
            for close in reversed(history.closes)
        ),
    )
    selected = history_at(CALENDAR, history, periods=PERIODS, origin=REVIEW)
    assert history_at(CALENDAR, reordered, periods=PERIODS, origin=REVIEW) == selected
    assert [a.value for c in selected.closes for a in c.amounts] == [10000, 12000, 13000, 15000]
    with pytest.raises(ValueError, match="one revision"):
        review_at(CALENDAR, history, periods=PERIODS, revisions=PINS[:1], cutoff=REVIEW)
    with pytest.raises(ValueError, match="missing"):
        review_at(CALENDAR, history, periods=PERIODS, revisions=PINS[::-1], cutoff=REVIEW)


def test_copied_input_and_backdated_signatures_are_rejected() -> None:
    history = fixture()
    invalid = CALENDAR.model_copy(update={"periods": CALENDAR.periods[::-1]})
    with pytest.raises(ValueError, match="contiguous"):
        history_at(invalid, history, periods=PERIODS, origin=REVIEW)
    with pytest.raises(ValueError, match="contiguous"):
        forecast_targets(invalid, issued_at=JAN - TICK, first=PERIODS[0], horizon=2)
    for updates in ({"signed_at": FIRST - TICK}, {"known_at": FIRST}, {"known_at": CHANGE - TICK}):
        copied = correction().model_copy(update=updates)
        source = history.model_copy(update={"closes": (*history.closes, copied)})
        with pytest.raises(ValueError):
            history_at(CALENDAR, source, periods=PERIODS, origin=CHANGE)


def test_missing_and_repeated_series_are_counted_together() -> None:
    first = fixture().closes[0]
    changed = first.model_copy(
        update={"amounts": first.amounts[:1] * 2 + (Amount(series="PRIVATE", value=0),)}
    )
    with pytest.raises(ValueError, match="1 missing, 1 repeated, 1 extra") as failure:
        history_at(
            CALENDAR,
            CloseHistory(source_revision="bad", closes=(changed,)),
            periods=PERIODS[:1],
            origin=REVIEW,
        )
    assert "PRIVATE" not in str(failure.value)


def test_selection_binds_calendar_cutoff_and_policy_separately() -> None:
    """Hold the selected closes fixed while changing one part of the selection."""
    history = fixture()
    later = Period(label="2026-03", start=MAR, end=MAR + timedelta(days=31))
    extended = CALENDAR.model_copy(update={"periods": (*CALENDAR.periods, later)})
    views = [
        history_at(CALENDAR, history, periods=PERIODS, origin=REVIEW),
        history_at(extended, history, periods=PERIODS, origin=REVIEW),
        history_at(CALENDAR, history, periods=PERIODS, origin=REVIEW + TICK),
        review_at(CALENDAR, history, periods=PERIODS, revisions=PINS, cutoff=REVIEW),
    ]
    assert all(view.closes == history.closes for view in views)
    assert len({view.source_digest for view in views}) == 1
    assert len({view.selection_digest for view in views}) == 4


def test_later_incomplete_revision_invalidates_the_extract() -> None:
    """Never present a damaged extract as valid for an earlier cutoff."""
    change = correction()
    partial = change.model_copy(update={"amounts": change.amounts[:1]})
    history = CloseHistory(source_revision="broken", closes=(*fixture().closes, partial))
    with pytest.raises(ValueError, match="1 missing"):
        history_at(CALENDAR, history, periods=PERIODS, origin=REVIEW)
    with pytest.raises(ValueError, match="1 missing"):
        review_at(CALENDAR, history, periods=PERIODS, revisions=PINS, cutoff=REVIEW)


@pytest.mark.parametrize("nested", [False, True])
def test_unknown_field_names_are_not_diagnostics(nested: bool) -> None:
    """Reject private keys before they reach exception paths or structured fields."""
    import json

    from ml_contracts.errors import ErrorEnvelope
    from pydantic import ValidationError

    payload = json.loads(fixture().model_dump_json())
    item = payload["closes"][0]["amounts"][0] if nested else payload
    item["PRIVATE_KEY\nSECOND_LINE"] = "PRIVATE_VALUE"
    with pytest.raises(ValidationError) as error:
        CloseHistory.model_validate_json(json.dumps(payload))
    messages = [e.model_dump_json() for e in ErrorEnvelope.from_validation_error(error.value)]
    assert messages
    for output in [*messages, str(error.value)]:
        assert "PRIVATE" not in output and "SECOND_LINE" not in output


def test_json_arrays_replay_while_python_lists_fail() -> None:
    """Require strict tuple inputs in Python and accept JSON arrays on replay."""
    history = fixture()
    assert CloseHistory.model_validate_json(history.model_dump_json()) == history
    assert FiscalCalendar.model_validate_json(CALENDAR.model_dump_json()) == CALENDAR
    with pytest.raises(ValueError, match="tuple"):
        CloseHistory.model_validate(dict(source_revision="source", closes=list(history.closes)))


def test_spending_variance_has_opposite_sign_to_budget_prediction_error() -> None:
    """Keep the historical USD expense ledger unchanged when reviewing a later close."""
    original = fixture()
    revised = CloseHistory(source_revision="new", closes=(*original.closes, correction()))
    for revision, expected in [("jan-v1", (-600, -600)), ("jan-v2", (-500, -600))]:
        selection = review_at(
            CALENDAR, revised, periods=PERIODS, revisions=(revision, "feb-v1"), cutoff=CHANGE
        )
        actual = {(c.period, a.series): a.value for c in selection.closes for a in c.amounts}
        variance = [
            actual[r["period"], r["center"]] - int(r["budget"])
            for r in sorted(ledger(), key=lambda x: (x["period"], x["center"]))
        ]
        assert variance == [*expected, -600, -600]
