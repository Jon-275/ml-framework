"""Check each fiscal forecast against an independent two-series ledger."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from fractions import Fraction
from itertools import accumulate

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ml_contracts import canonical_digest
from ml_framework import forecast_horizons as fh
from ml_framework import vintage_backtest as vb
from ml_framework.fiscal_periods import Amount, Close, CloseHistory, FiscalCalendar, Period, Unit

DAY = timedelta(days=1)
TICK = timedelta(microseconds=1)
START = datetime(2025, 1, 1, tzinfo=UTC)
DATES = tuple(START + 7 * weeks * DAY for weeks in accumulate([4, 4, 5] * 4, initial=0))
LABELS = tuple(f"P{i + 1}" for i in range(11))
A = (10, 20, 16, 28, 24, 38, 50, 51, 72, 64, 66)
B = (0, 0, 0, 0, 0, -7, -10, 0, 3, -1, 9)
UNIT = Unit(currency="USD", basis="accrual", minor_per_major=100)
CALENDAR = FiscalCalendar(
    unit=UNIT,
    series=("B", "A"),
    periods=tuple(Period(label=p, start=DATES[i], end=DATES[i + 1]) for i, p in enumerate(LABELS)),
)
ISSUES = tuple(
    vb.Origin(issued_at=DATES[i] - DAY, training_end=LABELS[i - 2], first_target=LABELS[i])
    for i in (5, 7, 9)
)
PLAN = vb.VintagePlan(origins=ISSUES, window=4, horizon=2, season=2)
PINS = tuple(f"v{i}" for i in range(5, 11))
CUTOFF = DATES[11] + 10 * DAY


def close(i: int, a: int, when: datetime | None = None, revision: str | None = None) -> Close:
    stamp = when or DATES[i + 1] + DAY
    return Close(
        period=LABELS[i],
        revision=revision or f"v{i}",
        unit=UNIT,
        signed_at=stamp,
        known_at=stamp,
        amounts=(Amount(series="B", value=B[i]), Amount(series="A", value=a)),
    )


CLOSES = tuple(close(i, a) for i, a in enumerate(A))
HISTORY = CloseHistory(source_revision="extract-1", closes=CLOSES)


def run(
    history: CloseHistory = HISTORY,
    plan: vb.VintagePlan = PLAN,
    pins: tuple[str, ...] = PINS,
    cutoff: datetime = CUTOFF,
) -> vb.Backtest:
    return vb.compare_vintages(CALENDAR, history, plan, cutoff=cutoff, revisions=pins)


@settings(max_examples=20, deadline=None)
@given(
    st.lists(
        st.sampled_from(["reverse", "missing", "append", "repin", "original"]),
        min_size=1,
        max_size=7,
    )
)
def test_replay_after_corrections_and_refusals(actions: list[str]) -> None:
    original = run()
    addition = close(10, 101, CUTOFF, "revised")
    revised = CloseHistory(source_revision="extract-2", closes=(*CLOSES, addition))
    for action in actions:
        if action == "missing":
            with pytest.raises(ValueError, match="missing"):
                run(pins=(*PINS[:-1], "absent"))
        elif action == "reverse":
            assert run(CloseHistory(source_revision="extract-1", closes=CLOSES[::-1])) == original
        elif action == "original":
            assert run() == original
        else:
            repin = action == "repin"
            result = run(revised, pins=(*PINS[:-1], "revised") if repin else PINS)
            assert result.source_digest != original.source_digest
            for i, (before, after) in enumerate(zip(original.folds, result.folds, strict=True)):
                assert after.forecast_digest == before.forecast_digest
                assert after.training_digest == before.training_digest
                assert (after.review_digest != before.review_digest) == (repin and i == 2)
                assert [r.forecast for r in after.rows] == [r.forecast for r in before.rows]
            assert sum(r.actual for r in result.folds[-1].rows) == 138 + 35 * repin
    assert run() == original


def test_ledger_by_issue_series_and_horizon() -> None:
    # Each row gives the pinned amounts, level, seasonal pair, drift pair and scale.
    expected = (
        {"A": ((38, 50), 28, (28, 16), (40, 46), 7), "B": ((-7, -10), 0, (0, 0), (0, 0), 0)},
        {
            "A": ((51, 72), 38, (38, 24), (Fraction(158, 3), 60), 9),
            "B": ((0, 3), -7, (-7, 0), (Fraction(-35, 3), -14), Fraction(7, 2)),
        },
        {
            "A": ((64, 66), 51, (51, 50), (69, 78), Fraction(39, 2)),
            "B": ((-1, 9), 0, (0, -10), (0, 0), Fraction(17, 2)),
        },
    )
    result = run()
    assert result.source_digest == HISTORY.digest() and result.source_revision == "extract-1"
    assert result.unit == UNIT and result.cutoff == CUTOFF and result.zero_scale_rows == 2
    assert len(result.folds) == 3
    for i, fold in enumerate(result.folds):
        assert fold.issued_at == ISSUES[i].issued_at
        assert fold.training_revisions == tuple(f"v{k}" for k in range(2 * i, 2 * i + 4))
        assert len(fold.rows) == 4
        assert {(r.forecast.series, r.forecast.horizon) for r in fold.rows} == {
            ("A", 1),
            ("A", 2),
            ("B", 1),
            ("B", 2),
        }
        for row in fold.rows:
            f = row.forecast
            actual, level, seasonal, drift, scale = expected[i][f.series]
            h = f.horizon - 1
            assert f.target == LABELS[5 + 2 * i + h] and f.lead == h + 2
            assert (row.actual, row.revision) == (actual[h], PINS[2 * i + h])
            assert (f.naive, f.seasonal, f.drift, f.scale) == (level, seasonal[h], drift[h], scale)


def test_revision_boundary_and_independent_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    original = run()
    seen = []
    fit = vb._fit

    def observe(values: tuple[int, ...], season: int) -> object:
        seen.append((values, season))
        return fit(values, season)

    monkeypatch.setattr(vb, "_fit", observe)
    for delay in (TICK, timedelta()):
        seen.clear()
        correction = close(5, 100, ISSUES[1].issued_at + delay, "late")
        revised = CloseHistory(source_revision="new", closes=(*CLOSES, correction))
        result = run(revised)
        assert result.folds[0] == original.folds[0]
        assert (result.folds[1].forecast_digest != original.folds[1].forecast_digest) == (not delay)
        assert result.folds[2].forecast_digest != original.folds[2].forecast_digest
        assert [f.review_digest for f in result.folds] == [f.review_digest for f in original.folds]
        assert sorted(seen) == sorted(
            (v, 2)
            for v in [
                A[:4],
                B[:4],
                (16, 28, 24, 38 if delay else 100),
                B[2:6],
                (24, 100, 50, 51),
                B[4:8],
            ]
        )
        assert result.folds[1].rows[0].forecast.naive == (38 if delay else 100)


def test_new_outcomes_never_enter_previous_forecasts() -> None:
    baseline = run()
    changed = CloseHistory(
        source_revision="updated",
        closes=tuple(close(i, a + 100000 if i >= 4 else a) for i, a in enumerate(A)),
    )
    fold = run(changed).folds[0]
    assert fold.forecast_digest == baseline.folds[0].forecast_digest
    assert fold.review_digest != baseline.folds[0].review_digest
    assert [r.forecast for r in fold.rows] == [r.forecast for r in baseline.folds[0].rows]
    old = ISSUES[0]
    moved = old.model_copy(update={"issued_at": old.issued_at - timedelta(hours=1)})
    earlier = run(plan=PLAN.model_copy(update={"origins": (moved, *ISSUES[1:])}))
    assert earlier.folds[0].forecast_digest != fold.forecast_digest
    assert earlier.folds[0].rows == baseline.folds[0].rows


def test_replay_and_failure_are_atomic(monkeypatch: pytest.MonkeyPatch) -> None:
    original = run()
    fit = vb._fit
    calls = 0

    def fail(values: tuple[int, ...], season: int) -> object:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ArithmeticError("PRIVATE")
        return fit(values, season)

    with monkeypatch.context() as patch:
        patch.setattr(vb, "_fit", fail)
        with pytest.raises(ValueError, match="missing"):
            run(pins=(*PINS[:-1], "PRIVATE"))
        with pytest.raises(ValueError, match="unavailable"):
            run(cutoff=DATES[11] + DAY - TICK)
        partial = close(10, 65, CUTOFF, "other").model_copy(update={"amounts": ()})
        with pytest.raises(ValueError, match="missing"):
            run(CloseHistory(source_revision="new", closes=(*CLOSES, partial)))
        assert calls == 0
        with pytest.raises(ValueError, match="origin 1") as error:
            run()
        assert calls == 2 and "PRIVATE" not in str(error.value)
    assert run() == original


@pytest.mark.parametrize(
    "update",
    [
        {"season": 0},
        {"window": True},
        {"window": 3},
        {"window": 5},
        {"horizon": 0},
        {"origins": ()},
        {"origins": ISSUES[::-1]},
        {
            "origins": (
                ISSUES[0],
                ISSUES[1].model_copy(
                    update={
                        "issued_at": ISSUES[0].issued_at.astimezone(timezone(timedelta(hours=2)))
                    }
                ),
                ISSUES[2],
            )
        },
        {"origins": (ISSUES[0], ISSUES[1].model_copy(update={"training_end": "P4"}), ISSUES[2])},
        {"origins": (ISSUES[0].model_copy(update={"training_end": "P5"}), *ISSUES[1:])},
        {"origins": (ISSUES[0].model_copy(update={"issued_at": DATES[5]}), *ISSUES[1:])},
        {"origins": (ISSUES[0].model_copy(update={"training_end": "PRIVATE"}), *ISSUES[1:])},
    ],
)
def test_bad_plans_withhold_all_rows(update: dict[str, object]) -> None:
    with pytest.raises(ValueError) as error:
        run(plan=PLAN.model_copy(update=update))
    assert "PRIVATE" not in str(error.value)


@pytest.mark.parametrize(
    "pins", [PINS[:-1], PINS[::-1], (*PINS, "PRIVATE"), (*PINS[:-1], "PRIVATE")]
)
def test_reject_wrong_pins(pins: tuple[str, ...]) -> None:
    with pytest.raises(ValueError) as error:
        run(pins=pins)
    assert "PRIVATE" not in str(error.value)


def test_ledger_precision_and_private_diagnostics() -> None:
    large = 2**55 + 7
    history = CloseHistory(
        source_revision="PRIVATE", closes=tuple(close(i, a + large) for i, a in enumerate(A))
    )
    result = run(history)
    row = result.folds[1].rows[0]
    assert row.forecast.drift == large + Fraction(158, 3) and row.actual == large + 51
    for obj in (result, result.folds[1], row, row.forecast):
        assert str(large + 51) not in repr(obj) and "PRIVATE" not in repr(obj)
    assert vb.VintagePlan.model_validate_json(PLAN.model_dump_json()) == PLAN
    with pytest.raises(ValueError) as error:
        vb.VintagePlan.model_validate({"PRIVATE": large})
    assert "PRIVATE" not in str(error.value)


def test_gap_larger_than_season_and_changed_season() -> None:
    origin = ISSUES[0].model_copy(update={"first_target": "P10"})
    plan = vb.VintagePlan(origins=(origin,), season=2, horizon=2, window=4)
    fold = run(plan=plan, pins=PINS[-2:]).folds[0]
    assert [
        (r.forecast.lead, r.forecast.seasonal, r.forecast.drift)
        for r in fold.rows
        if r.forecast.series == "A"
    ] == [(6, 28, Fraction(64)), (7, 16, Fraction(70))]
    monthly = run(plan=plan.model_copy(update={"season": 1}), pins=PINS[-2:]).folds[0]
    assert monthly.forecast_digest != fold.forecast_digest
    assert monthly.review_digest == fold.review_digest


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "duplicate",
        "series",
        "horizon",
        "lead",
        "drift",
        "scale",
        "naive",
        "seasonal",
        "targets",
    ],
)
def test_corrupt_prediction_blocks_comparison(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    original = run()
    forecasts = tuple(row.forecast for row in original.folds[0].rows)
    first = forecasts[0]
    wrong: dict[str, object] = {
        "series": "PRIVATE",
        "lead": 1,
        "drift": float("inf"),
        "naive": True,
        "seasonal": 0.5,
        "scale": Fraction(-1),
    }
    if fault == "missing":
        broken = forecasts[1:]
    elif fault == "horizon":
        broken = (replace(first, horizon=2, lead=3), *forecasts[1:])
    elif fault == "targets":
        broken = tuple(replace(f, target="P7" if f.target == "P6" else "P6") for f in forecasts)
    elif fault == "duplicate":
        broken = (forecasts[-1], *forecasts[1:])
    else:
        damaged = replace(first)
        object.__setattr__(damaged, fault, wrong[fault])
        broken = (damaged, *forecasts[1:])

    def invalid(*args: object) -> tuple[vb.Forecast, ...]:
        return broken

    with monkeypatch.context() as patch:
        patch.setattr(vb, "_forecast", invalid)
        with pytest.raises(ValueError, match="forecast|predictions") as error:
            run(plan=PLAN.model_copy(update={"origins": ISSUES[:1]}), pins=PINS[:2])
        assert "PRIVATE" not in str(error.value)
    assert run() == original


def test_overlap_refused_even_with_matching_pins() -> None:
    first = ISSUES[0].model_copy(update={"first_target": "P7"})
    plan = PLAN.model_copy(update={"origins": (first, *ISSUES[1:])})
    with pytest.raises(ValueError, match="non-overlapping"):
        run(plan=plan, pins=("v6", "v7", *PINS[2:]))


def test_forecast_identity_binds_exact_outputs_and_settings() -> None:
    fold = run().folds[0]
    assert fold.forecast_digest == canonical_digest(
        {
            "method": "fiscal-naive-seasonal-drift-v1",
            "training": fold.training_digest,
            "season": 2,
            "forecasts": [
                ["A", "P6", 1, 2, 28, 28, "40", "7"],
                ["B", "P6", 1, 2, 0, 0, "0", "0"],
                ["A", "P7", 2, 3, 28, 16, "46", "7"],
                ["B", "P7", 2, 3, 0, 0, "0", "0"],
            ],
        }
    )
    flat = CloseHistory(source_revision="flat", closes=tuple(close(i, 0) for i in range(11)))
    two = run(flat).folds[0]
    one = run(flat, PLAN.model_copy(update={"season": 1})).folds[0]
    assert two.training_digest == one.training_digest
    assert two.rows == one.rows
    assert two.forecast_digest != one.forecast_digest


# Synthetic accrual USD cents. Columns follow BOOKS, rows are FY25 periods 9–12.
# Both budgets and their signing date precede all forecast origins.
BOOKS = ("east-revenue", "west-revenue", "east-expense", "west-expense")
BUDGET_AT = datetime(2025, 1, 15, tzinfo=UTC)
BUDGET = (
    (525000, 417000, 266000, 168000),
    (432000, 332000, 213000, 134000),
    (438000, 340000, 215000, 137000),
    (661000, 503000, 319000, 203000),
)
FIRST_CLOSE = (
    (531050, 419100, 268100, 171230),
    (431000, 331990, 210900, 135040),
    (437250, 342000, 215000, 0),
    (660800, 504000, 318900, -1520),
)
RESTATED = (531050, 419100, 261100, 171230)


@settings(max_examples=8, deadline=None)
@given(st.permutations(("first", "restated", "absent", "wrong-currency")))
def test_two_issues_keep_frozen_forecasts_after_a_late_credit(actions: list[str]) -> None:
    """A credit posted one tick after issue two can flip variance only on re-review."""
    first = fiscal_replay("original")
    for action in actions:
        if action in ("absent", "wrong-currency"):
            with pytest.raises(ValueError, match="missing|reporting unit"):
                fiscal_replay(action)
            continue
        reviewed = fiscal_replay(action)
        assert len(reviewed.folds) == 2
        assert reviewed.unit == UNIT
        assert [fold.issued_at.date().isoformat() for fold in reviewed.folds] == [
            "2025-09-19",
            "2025-11-21",
        ]
        for i, (before, after) in enumerate(zip(first.folds, reviewed.folds, strict=True)):
            assert before.forecast_digest == after.forecast_digest
            assert before.training_digest == after.training_digest
            assert (before.review_digest != after.review_digest) == (
                action == "restated" and i == 0
            )
            assert len(after.rows) == 8
            assert after.training_revisions[-1] == ("signed-30", "signed-32")[i]
        audit_books(reviewed, restated=action == "restated")
    assert fiscal_replay("original") == first


def fiscal_replay(action: str) -> vb.Backtest:
    """Issue twice with one unpublished period, then review the named signed closes."""
    weeks = [4, 4, 5] * 11 + [4, 4, 6]
    start = datetime(2023, 1, 29, tzinfo=UTC)
    dates = [start + timedelta(weeks=w) for w in accumulate(weeks, initial=0)]
    calendar = FiscalCalendar(
        unit=UNIT,
        series=BOOKS,
        periods=tuple(Period(label=f"p{i}", start=dates[i], end=dates[i + 1]) for i in range(36)),
    )
    origins = tuple(
        vb.Origin(issued_at=dates[i] - 2 * DAY, training_end=f"p{i - 2}", first_target=f"p{i}")
        for i in (32, 34)
    )
    closes = []
    for i, length in enumerate(weeks):
        rates = (100000 + 200 * i, 80000 + 100 * i, 50000 + 100 * i, 30000 + 150 * i)
        values = FIRST_CLOSE[i - 32] if i >= 32 else tuple(rate * length for rate in rates)
        amounts = tuple(Amount(series=s, value=v) for s, v in zip(BOOKS, values, strict=True))
        closes.append(
            Close(
                period=f"p{i}",
                revision=f"signed-{i}",
                unit=UNIT,
                signed_at=dates[i + 1] + 3 * DAY,
                known_at=dates[i + 1] + 4 * DAY,
                amounts=amounts,
            )
        )
    if action == "absent":
        closes[34] = closes[34].model_copy(update={"amounts": closes[34].amounts[:-1]})
    if action == "wrong-currency":
        euro = UNIT.model_copy(update={"currency": "EUR"})
        closes[34] = closes[34].model_copy(update={"unit": euro})
    issue = origins[1].issued_at
    credit = Close(
        period="p32",
        revision="credit",
        unit=UNIT,
        signed_at=issue - TICK,
        known_at=issue + TICK,
        amounts=tuple(Amount(series=s, value=v) for s, v in zip(BOOKS, RESTATED, strict=True)),
    )
    if action != "original":
        closes.append(credit)
    history = CloseHistory(
        source_revision="initial" if action == "original" else "review", closes=tuple(closes)
    )
    plan = vb.VintagePlan(origins=origins, window=24, season=12, horizon=2)
    cutoff = datetime(2026, 2, 6, tzinfo=UTC)
    revisions = (
        "credit" if action == "restated" else "signed-32",
        "signed-33",
        "signed-34",
        "signed-35",
    )
    result = vb.compare_vintages(calendar, history, plan, cutoff=cutoff, revisions=revisions)
    report = fh.report_horizons(
        calendar, history, plan, cutoff=cutoff, revisions=revisions, half_widths=(0, 0)
    )
    for h, group in enumerate(report.horizons, 1):
        assert group.metrics and group.matched == 8 and group.unsupported == 0
        for method in ("naive", "seasonal", "drift"):
            score = getattr(group.metrics, method)
            errors = [
                getattr(r.forecast, method) - r.actual
                for f in result.folds
                for r in f.rows
                if r.forecast.horizon == h
            ]
            assert score.bias == sum(errors, Fraction()) / 8
            assert score.mae == sum(map(abs, errors), Fraction()) / 8
    return result


def audit_books(result: vb.Backtest, *, restated: bool) -> None:
    """Cross-check each method against hand controls. Shared periods preclude independent bounds."""
    # First and last signed close of each 24-period training window, then last year's targets.
    opening = ((405600, 322800, 202800, 124200), (407200, 323600, 203600, 125400))
    latest = ((424000, 332000, 212000, 138000), FIRST_CLOSE[0])
    seasonal = (
        (520000, 410000, 260000, 165000),
        (416800, 328400, 208400, 132600),
        (417600, 328800, 208800, 133200),
        (523000, 411500, 261500, 167250),
    )
    # Actual, actual minus budget and gross absolute error by horizon and stream.
    expected = {
        (1, "revenue"): (1729400, 9400, 10900),
        (1, "expense"): (647330, -138670, 145130) if restated else (654330, -131670, 142330),
        (2, "revenue"): (1927790, -210, 2210),
        (2, "expense"): (663320, -205680, 207760),
    }
    for (horizon, stream), control in expected.items():
        actual = variance = absolute = 0
        for i, fold in enumerate(result.folds):
            assert BUDGET_AT < fold.issued_at
            j = i * 2 + horizon - 1
            rows = {r.forecast.series: r for r in fold.rows if r.forecast.horizon == horizon}
            assert set(rows) == set(BOOKS)
            revised = restated and j == 0
            for k, account in enumerate(BOOKS):
                if not account.endswith(stream):
                    continue
                row = rows[account]
                f = row.forecast
                assert (f.target, f.lead) == (f"p{32 + j}", horizon + 1)
                assert row.revision == ("credit" if revised else f"signed-{32 + j}")
                assert row.actual == (RESTATED if revised else FIRST_CLOSE[j])[k]
                actual += row.actual
                delta = row.actual - BUDGET[j][k]
                variance += delta
                absolute += abs(delta)
                if j == 0 and account == "east-expense":
                    assert delta == (-4900 if revised else 2100)
                last = latest[i][k]
                drift = last + Fraction((last - opening[i][k]) * (horizon + 1), 23)
                # Forecast bias is prediction minus actual, opposite to spending variance.
                assert (f.naive - row.actual, f.seasonal - row.actual, f.drift - row.actual) == (
                    last - row.actual,
                    seasonal[j][k] - row.actual,
                    drift - row.actual,
                )
        assert (actual, variance, absolute) == control
