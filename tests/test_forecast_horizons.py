"""Reconcile reported bands to a hand ledger independent of the forecasting code."""

from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from fractions import Fraction as Q

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ml_contracts import canonical_digest
from ml_framework import fiscal_periods as fp
from ml_framework import forecast_horizons as fh
from ml_framework import vintage_backtest as vb

# P6 through P11 in fiscal order. Each pair lists A then B.
# Columns are signed close, naive, seasonal and drift in cents.
LEDGER = (
    ((38, 28, 28, 40), (-7, 0, 0, 0)),
    ((50, 28, 16, 46), (-10, 0, 0, 0)),
    ((51, 38, 38, Q(158, 3)), (0, -7, -7, Q(-35, 3))),
    ((72, 38, 24, 60), (3, -7, 0, -14)),
    ((64, 51, 51, 69), (-1, 0, 0, 0)),
    ((66, 51, 50, 78), (9, 0, -10, 0)),
)
DAY = timedelta(days=1)
START = datetime(2025, 1, 1, tzinfo=UTC)
DATES = tuple(START + 7 * DAY * w for w in (0, 4, 8, 13, 17, 21, 26, 30, 34, 39, 43, 47))
CUTOFF = DATES[-1] + 10 * DAY
PINS = tuple(f"v{i}" for i in range(5, 11))
UNIT = fp.Unit(currency="USD", basis="accrual", minor_per_major=100)
CALENDAR = fp.FiscalCalendar(
    periods=tuple(
        fp.Period(label=f"P{i + 1}", start=DATES[i], end=DATES[i + 1]) for i in range(11)
    ),
    series=("B", "A"),
    unit=UNIT,
)
PLAN = vb.VintagePlan(
    window=4,
    season=2,
    horizon=2,
    origins=tuple(
        vb.Origin(issued_at=DATES[i] - DAY, training_end=f"P{i - 1}", first_target=f"P{i + 1}")
        for i in (5, 7, 9)
    ),
)


def extract(offset: int = 0) -> fp.CloseHistory:
    amounts = [(10, 0), (20, 0), (16, 0), (28, 0), (24, 0)] + [(a[0], b[0]) for a, b in LEDGER]
    versions = []
    for i, (a, b) in enumerate(amounts):
        when = DATES[i + 1] + DAY
        versions.append(
            fp.Close(
                period=f"P{i + 1}",
                revision=f"v{i}",
                unit=UNIT,
                signed_at=when,
                known_at=when,
                amounts=(
                    fp.Amount(series="A", value=a + offset),
                    fp.Amount(series="B", value=b + offset),
                ),
            )
        )
    return fp.CloseHistory(source_revision="PRIVATE", closes=tuple(versions))


HISTORY = extract()


def report(
    widths: tuple[int | None, ...] = (5, 10),
    history: fp.CloseHistory = HISTORY,
    pins: tuple[str, ...] = PINS,
    cutoff: datetime = CUTOFF,
) -> fh.HorizonReport:
    return fh.report_horizons(
        CALENDAR, history, PLAN, cutoff=cutoff, revisions=pins, half_widths=widths
    )


@settings(max_examples=16, deadline=None)
@given(
    st.lists(
        st.sampled_from(["missing", "early", "reverse", "mask", "restore"]), min_size=1, max_size=6
    )
)
def test_recovery(actions: list[str]) -> None:
    original = report()
    for action in actions:
        if action == "missing":
            with pytest.raises(ValueError, match="missing"):
                report(pins=(*PINS[:-1], "PRIVATE"))
        elif action == "early":
            with pytest.raises(ValueError, match="unavailable"):
                report(cutoff=DATES[-1] + DAY - timedelta(microseconds=1))
        elif action == "mask":
            assert report((None, None)).total.metrics is None
        elif action == "reverse":
            assert (
                report(history=HISTORY.model_copy(update={"closes": HISTORY.closes[::-1]}))
                == original
            )
        else:
            assert report() == original
    assert report() == original


def check_group(group: fh.Summary, periods: list[int], widths: tuple[int | None, ...]) -> None:
    included = [i for i in periods if widths[i % 2] is not None]
    assert group.matched == len(periods) * 2
    assert group.unsupported == 2 * (len(periods) - len(included))
    assert group.zero_scale == sum(i < 2 for i in periods)
    assert group.reason == ("no band declared" if group.unsupported else None)
    if not included:
        assert group.metrics is None
        return
    assert group.metrics is not None
    for column, method in enumerate(("naive", "seasonal", "drift"), 1):
        stat = getattr(group.metrics, method)
        n = hits = 0
        prediction = actual = absolute = Q(0)
        for i in included:
            width = widths[i % 2]
            assert width is not None
            for row in LEDGER[i]:
                n += 1
                value = Q(row[column])
                prediction += value
                actual += row[0]
                absolute += abs(value - row[0])
                hits += int(value - width <= row[0] <= value + width)
        assert stat.predicted == prediction and stat.actual == actual
        assert stat.signed == prediction - actual and stat.absolute == absolute
        assert stat.bias == (prediction - actual) / n and stat.mae == absolute / n
        assert stat.hits == hits and stat.count == n and stat.coverage == Q(hits, n)


@pytest.mark.parametrize(
    "widths", [(5, 10), (5, None), (None, 10), (None, None), (0, 0), (7, 7), (2, 4), (20, 8)]
)
def test_every_period_and_horizon_against_the_ledger(widths: tuple[int | None, ...]) -> None:
    result = report(widths)
    assert result.half_widths == widths and result.unit == UNIT
    assert len(result.periods) == 6 and len(result.horizons) == 2
    for i, item in enumerate(result.periods):
        assert item.target == f"P{i + 6}" and item.horizon == 1 + i % 2
        assert item.lead == 2 + i % 2
        assert item.issued_at == DATES[5 + 2 * (i // 2)] - DAY
        assert item.revision == PINS[i]
        check_group(item.summary, [i], widths)
    for i, group in enumerate(result.horizons):
        check_group(group, [i, i + 2, i + 4], widths)
    check_group(result.total, list(range(6)), widths)
    assert sum(item.summary.matched for item in result.periods) == result.total.matched
    assert sum(g.unsupported for g in result.horizons) == result.total.unsupported


def test_scores_are_private_and_exact_above_float_precision() -> None:
    offset = 2**55 + 7
    result = report(history=extract(offset))
    assert result.total.metrics is not None
    drift = result.total.metrics.drift
    assert drift.predicted == 320 + 12 * offset and drift.actual == 335 + 12 * offset
    assert drift.bias == Q(-5, 4) and drift.mae == Q(277, 36) and drift.coverage == Q(7, 12)
    for item in (result, result.periods[0], result.total, result.total.metrics, drift):
        assert "PRIVATE" not in repr(item) and str(drift.actual) not in repr(item)
    assert "v5" not in repr(result.periods[0])


def test_separate_review_and_band_identities() -> None:
    original = report()
    altered = report((6, 10))
    assert original.source_digest == HISTORY.digest() and original.source_revision == "PRIVATE"
    assert original.cutoff == CUTOFF
    assert len(original.identities) == 3
    close = next(c for c in HISTORY.closes if c.period == "P11")
    east, west = close.amounts
    revision = close.model_copy(
        update={
            "signed_at": CUTOFF,
            "known_at": CUTOFF,
            "revision": "new",
            "amounts": (east.model_copy(update={"value": 101}), west),
        }
    )
    corrected = fp.CloseHistory(source_revision="new", closes=(*HISTORY.closes, revision))
    pinned = report(history=corrected)
    revised = report(history=corrected, pins=(*PINS[:-1], "new"))
    assert pinned.source_digest != original.source_digest
    assert pinned.identities == original.identities
    assert pinned.periods == original.periods
    assert pinned.periods[:-1] == revised.periods[:-1]
    assert revised.total.metrics is not None
    assert revised.total.metrics.drift.signed == -50
    backtest = vb.compare_vintages(CALENDAR, HISTORY, PLAN, cutoff=CUTOFF, revisions=PINS)
    for i, (prior, different, later) in enumerate(
        zip(original.identities, altered.identities, revised.identities, strict=True)
    ):
        fold = backtest.folds[i]
        assert prior.issued_at == fold.issued_at
        assert prior.band_digest == canonical_digest(
            {
                "rule": "fiscal-symmetric-inclusive-v1",
                "forecast": fold.forecast_digest,
                "half_widths": [5, 10],
            }
        )
        assert (
            prior.forecast_digest
            == different.forecast_digest
            == later.forecast_digest
            == fold.forecast_digest
        )
        assert (
            prior.training_digest
            == different.training_digest
            == later.training_digest
            == fold.training_digest
        )
        assert prior.review_digest == different.review_digest == fold.review_digest
        assert (prior.review_digest != later.review_digest) == (i == 2)
        assert prior.band_digest == later.band_digest != different.band_digest
    assert len({item.band_digest for item in original.identities}) == 3
    assert report() == original


@pytest.mark.parametrize(
    "bad", [(0,), (), (0, 1, 2), (True, 4), (1, -1), (1, 0.0), ("PRIVATE", 5), [1, 2]]
)
def test_invalid_bands_fail_privately(bad: tuple[int | None, ...]) -> None:
    with pytest.raises(ValueError, match="half-width") as error:
        report(bad)
    assert "PRIVATE" not in str(error.value)


def test_future_revision_and_late_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    original = report()
    close = next(c for c in HISTORY.closes if c.period == "P6")
    a, b = close.amounts
    for delay in (timedelta(), timedelta(microseconds=1)):
        when = PLAN.origins[1].issued_at + delay
        change = close.model_copy(
            update={
                "known_at": when,
                "signed_at": when,
                "revision": "late",
                "amounts": (a.model_copy(update={"value": 100}), b),
            }
        )
        revised = report(
            history=fp.CloseHistory(source_revision="update", closes=(*HISTORY.closes, change))
        )
        assert revised.identities[0] == original.identities[0]
        assert (revised.identities[1].band_digest == original.identities[1].band_digest) == bool(
            delay
        )
        assert revised.identities[2].band_digest != original.identities[2].band_digest
        assert revised.periods[:2] == original.periods[:2]
    score = fh._score
    calls = 0

    def fail(actuals: tuple[int, ...], forecasts: Iterable[int | Q], width: int) -> fh.Score:
        nonlocal calls
        calls += 1
        if calls == 18:
            raise ArithmeticError("PRIVATE")
        return score(actuals, forecasts, width)

    with monkeypatch.context() as patch:
        patch.setattr(fh, "_score", fail)
        with pytest.raises(ValueError, match="calculation") as error:
            report()
        assert calls == 18 and "PRIVATE" not in str(error.value)
    assert report() == original


def test_exact_match_bands_are_distinct_from_masks() -> None:
    amounts = (fp.Amount(series="A", value=0), fp.Amount(series="B", value=0))
    flat = fp.CloseHistory(
        source_revision="flat",
        closes=tuple(c.model_copy(update={"amounts": amounts}) for c in HISTORY.closes),
    )
    exact = report((0, 0), history=flat)
    mixed = report((0, None), history=flat)
    for full, partial in zip(exact.identities, mixed.identities, strict=True):
        assert full.forecast_digest == partial.forecast_digest
        assert full.band_digest != partial.band_digest
    assert exact.total.metrics is not None and mixed.total.metrics is not None
    assert exact.total.zero_scale == mixed.total.zero_scale == 12
    assert exact.total.unsupported == 0 and mixed.total.unsupported == 6
    assert mixed.horizons[1].metrics is None
    for metrics, count in ((exact.total.metrics, 12), (mixed.total.metrics, 6)):
        for stat in (metrics.naive, metrics.seasonal, metrics.drift):
            assert stat.hits == stat.count == count
            assert stat.coverage == 1 and stat.mae == stat.bias == 0


def test_rolling_choice_is_fixed_before_the_last_window() -> None:
    development, final = temporal_review(HISTORY)
    assert [x.target for x in development.periods] == ["P6", "P8"]
    assert [x.target for x in final.periods] == ["P10", "P11"]
    check_group(development.total, [0, 2], (5, 10))
    check_group(final.total, [4, 5], (5, 10))
    assert final.horizons[0].metrics is not None
    assert final.horizons[0].metrics.drift.mae == 3
    changed = fp.CloseHistory(
        source_revision="perturbed",
        closes=tuple(
            c.model_copy(
                update={
                    "amounts": tuple(
                        a.model_copy(update={"value": a.value + 500}) for a in c.amounts
                    )
                }
            )
            if c.period in ("P10", "P11")
            else c
            for c in HISTORY.closes
        ),
    )
    earlier, later = temporal_review(changed)
    assert earlier == development
    assert later.total != final.total
    assert later.identities[0].forecast_digest == final.identities[0].forecast_digest


def temporal_review(history: fp.CloseHistory) -> tuple[fh.HorizonReport, fh.HorizonReport]:
    """Use only mature horizon-one errors to choose the method before the last issue."""
    decision = PLAN.origins[-1].issued_at
    available = fp.CloseHistory(
        source_revision="at-decision",
        closes=tuple(c for c in history.closes if c.known_at <= decision),
    )
    # P9 is not signed yet. Use the same horizon at both development origins.
    assert {c.period for c in available.closes} == {f"P{i}" for i in range(1, 9)}
    earlier = PLAN.model_copy(update={"origins": PLAN.origins[:2], "horizon": 1})
    rolling = fh.report_horizons(
        CALENDAR, available, earlier, cutoff=decision, revisions=("v5", "v7"), half_widths=(5,)
    )
    metrics = rolling.total.metrics
    assert metrics is not None
    losses = {name: getattr(metrics, name).mae for name in ("naive", "seasonal", "drift")}
    chosen = min(losses, key=losses.__getitem__)
    assert chosen == "drift" and losses[chosen] == Q(67, 12)
    final = fh.report_horizons(
        CALENDAR,
        history,
        PLAN.model_copy(update={"origins": PLAN.origins[-1:]}),
        cutoff=CUTOFF,
        revisions=PINS[-2:],
        half_widths=(5, 10),
    )
    assert final.horizons[0].metrics is not None
    assert getattr(final.horizons[0].metrics, chosen).count == 2
    return rolling, final


def test_final_window_must_be_disjoint_from_rolling_targets() -> None:
    issue = PLAN.origins[-1].model_copy(
        update={"issued_at": DATES[8] - DAY, "training_end": "P7", "first_target": "P9"}
    )
    overlap = PLAN.model_copy(update={"origins": (*PLAN.origins[:2], issue)})
    with pytest.raises(ValueError, match="non-overlapping"):
        fh.report_horizons(
            CALENDAR,
            HISTORY,
            overlap,
            cutoff=CUTOFF,
            revisions=(*PINS[:4], "v8", "v9"),
            half_widths=(5, 10),
        )
