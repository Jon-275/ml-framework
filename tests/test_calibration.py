"""Check calibration on disjoint synthetic windows, including the actual fit boundaries."""

from __future__ import annotations

import traceback
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ml_contracts import ModelContract, SplitSpec
from ml_delivery.demo import demo_model, synthetic_dataset
from ml_framework import calibration as cal
from ml_framework.data import keys
from ml_framework.monitoring import Outcome, WindowMember
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import Pipeline

START = datetime(2020, 1, 1, tzinfo=UTC)
MINUTE = timedelta(minutes=1)
DELAY = timedelta(seconds=30)


def fixture(
    horizon: int = 1,
) -> tuple[ModelContract, pd.DataFrame, cal.CalibrationPlan, tuple[Outcome, ...]]:
    spec, frame = synthetic_dataset(50)
    spec = spec.model_copy(update={"split": SplitSpec(strategy="temporal", label_horizon=horizon)})
    model = demo_model(spec)
    frame = frame.drop(columns=["renewed"])
    frame.loc[40:, "segment"] = "private_marker"
    members = tuple(
        WindowMember(key=k, scored_at=t, mature_at=t + DELAY)
        for k, t in zip(keys(frame, spec), frame.observed_at, strict=True)
    )
    plan = cal.CalibrationPlan(
        model_digest=model.digest(),
        members=members,
        selection_keys=(),
        fit_at=members[29].mature_at,
        calibrated_at=members[39].mature_at,
    )
    labels = tuple(
        Outcome(key=m.key, scored_at=m.scored_at, actual=i % 2, recorded_at=m.mature_at)
        for i, m in enumerate(members)
    )
    return model, frame, plan, labels


def test_fit_boundaries_and_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    from sklearn.compose import ColumnTransformer

    model, frame, plan, labels = fixture(2)
    events = []

    def trace(kind: str, cls: Any, method: str) -> None:
        original = getattr(cls, method)

        def observe(obj: Any, x: Any, y: Any, *args: Any, **kwargs: Any) -> Any:
            data = x.to_dict("records") if isinstance(x, pd.DataFrame) else list(x)
            events.append((kind, data, list(y)))
            return original(obj, x, y, *args, **kwargs)

        monkeypatch.setattr(cls, method, observe)

    trace("classifier", Pipeline, "fit")
    trace("features", ColumnTransformer, "fit_transform")
    trace("mapping", IsotonicRegression, "fit")

    def prepare(data: pd.DataFrame, targets: tuple[Outcome, ...]) -> cal.Prepared:
        return cal.prepare_calibration(
            model, data, plan, fit_outcomes=labels[:29][::-1], calibration_outcomes=targets
        )

    prepared = prepare(frame, labels[30:39])
    expected = events.copy()
    assert [name for name, _, _ in events] == ["classifier", "features", "mapping"]
    assert (
        events[0][1]
        == events[1][1]
        == frame.loc[:28, list(model.dataset.features)].to_dict("records")
    )
    assert events[0][2] == events[1][2] == [i % 2 for i in range(29)]
    assert len(events[2][1]) == 9 and events[2][2] == [i % 2 for i in range(30, 39)]
    events.clear()
    assert prepared == prepare(frame.iloc[::-1], labels[30:39][::-1]) and events == expected
    events.clear()
    changed = frame.copy()
    changed.loc[40:, "usage"] = 1000
    prepare(changed, labels[30:39])
    assert events == expected
    events.clear()
    swapped = tuple(r.model_copy(update={"actual": 1 - r.actual}) for r in labels)
    prepare(frame, swapped[30:39])
    assert events[:2] == expected[:2] and events[2] != expected[2]
    events.clear()
    for final in (labels[40:], swapped[40:], ()):
        report = cal.evaluate_calibration(prepared, final, as_of=labels[-1].recorded_at)
        assert report.raw.matched == report.calibrated.matched == len(final)
        assert report.support.purged == 2
        assert "private_marker" not in report.model_dump_json() + repr(prepared)
        assert labels[40].key not in repr(prepared)
    assert not events


def test_ties_and_outcome_accounting(monkeypatch: pytest.MonkeyPatch) -> None:
    model, frame, plan, labels = fixture(3)

    def fake(model: Any, data: pd.DataFrame) -> np.ndarray:
        if len(data) == 8:
            return np.array([0.2] * 4 + [0.8] * 4)
        return np.array([0.2, 0.8, 0.8, 0.2, 0.8, 0.1, 0.9, 0.35, 0.8, 0.8])

    monkeypatch.setattr(cal, "probabilities", fake)
    known = tuple(
        row.model_copy(update={"actual": value})
        for row, value in zip(labels[30:38], (0, 0, 0, 1, 0, 1, 1, 1), strict=True)
    )
    prepared = cal.prepare_calibration(
        model, frame, plan, fit_outcomes=labels[:28], calibration_outcomes=known
    )
    end = labels[-1].scored_at + timedelta(microseconds=1)
    final = tuple(
        row.model_copy(update={"actual": value})
        for row, value in zip(labels[40:43], (0, 0, 1), strict=True)
    )
    late = labels[43].model_copy(update={"recorded_at": end + timedelta(microseconds=1)})
    early = labels[49].model_copy(update={"recorded_at": end})
    result = cal.evaluate_calibration(prepared, (*final, late, early), as_of=end)
    assert result.raw.brier == pytest.approx(0.24)
    assert (result.raw.matched, result.raw.missing, result.raw.immature) == (3, 6, 1)
    assert [b.observed_rate for b in result.calibrated.bands] == [None, 0, None, 0.5, None]
    assert result.support.clipped == 2
    assert result.calibrated.brier == pytest.approx(11 / 48)
    # Verify both clipped endpoints and one interior interpolation separately.
    for row, expected in zip(labels[45:48], (0.25, 0.75, 0.375), strict=True):
        one = cal.evaluate_calibration(prepared, (row,), as_of=end)
        assert one.calibrated.brier == pytest.approx((expected - row.actual) ** 2)
        assert one.calibrated.bands[int(expected * 5)].mean_score == pytest.approx(expected)
    updated = cal.evaluate_calibration(
        prepared, (*final, late, early), as_of=labels[49].recorded_at
    )
    assert updated.raw.matched == updated.calibrated.matched == 5
    assert updated.raw.immature == 0 and updated.raw.missing == 5


@pytest.mark.parametrize(
    "problem",
    [
        "time",
        "reuse",
        "late",
        "immature",
        "duplicate",
        "orphan",
        "target",
        "copy",
        "missing",
        "constant",
        "null",
        "invalid",
        "rekey",
    ],
)
def test_preflight_before_fitting(problem: str, monkeypatch: pytest.MonkeyPatch) -> None:
    model, frame, plan, all_rows = fixture()
    labels = list(all_rows[:30])
    if problem == "time":
        plan = plan.model_copy(update={"fit_at": all_rows[30].scored_at})
    if problem == "reuse":
        plan = plan.model_copy(update={"selection_keys": (all_rows[40].key,)})
    if problem == "late":
        labels[0] = labels[0].model_copy(
            update={"recorded_at": plan.fit_at + timedelta(microseconds=1)}
        )
    if problem == "immature":
        row = plan.members[0].model_copy(update={"mature_at": plan.fit_at + MINUTE})
        plan = plan.model_copy(update={"members": (row, *plan.members[1:])})
    if problem == "duplicate":
        labels.append(
            labels[0].model_copy(update={"scored_at": START.astimezone(timezone(DELAY * 120))})
        )
    if problem == "orphan":
        labels.append(all_rows[40])
    if problem == "target":
        frame["renewed"] = 0
    if problem == "copy":
        model = model.model_copy(update={"model_id": "private_marker!"})
    if problem == "missing":
        labels.pop()
    if problem == "constant":
        labels = [r.model_copy(update={"actual": 0}) for r in labels]
    if problem == "null":
        frame.loc[0, "observed_at"] = pd.NaT
    if problem == "invalid":
        frame["usage"] = "private_marker"
    if problem == "rekey":
        frame.loc[0, "account_id"] = 200

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("unexpected fit")

    monkeypatch.setattr(Pipeline, "fit", forbidden)
    with pytest.raises(ValueError) as exc:
        cal.prepare_calibration(
            model, frame, plan, fit_outcomes=tuple(labels), calibration_outcomes=all_rows[30:40]
        )
    assert "private_marker" not in "".join(traceback.format_exception(exc.value))


def test_pooling_can_worsen_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    model, frame, plan, labels = fixture(7)
    grid = [0.1, 0.3, 0.5, 0.8]

    def fixed(classifier: Any, data: pd.DataFrame) -> np.ndarray:
        return np.array(grid + [0.5] * (len(data) - 4))

    monkeypatch.setattr(cal, "probabilities", fixed)
    plan = plan.model_copy(update={"selection_keys": (labels[0].key,)})
    prepared = cal.prepare_calibration(
        model, frame, plan, fit_outcomes=labels[:24], calibration_outcomes=labels[30:34]
    )
    final = (*labels[40:43], labels[43].model_copy(update={"actual": 0}))
    end = labels[-1].recorded_at
    result = cal.evaluate_calibration(prepared, final, as_of=end)
    assert result.raw.brier == pytest.approx(0.3475)
    assert result.calibrated.brier == pytest.approx(0.375)
    assert [b.matched for b in result.calibrated.bands] == [1, 0, 2, 0, 1]
    assert result.calibrated.bands[2].mean_score == 0.5
    assert result.support.fit.positives == 12
    assert result.support.calibration.positives == 2
    assert result.support.final == 10 and result.support.purged == 12
    empty = cal.evaluate_calibration(prepared, (), as_of=end)
    assert empty.raw.brier is empty.calibrated.brier is None
    for bad in ((labels[30],), (*final, final[0]), (final[0].model_copy(update={"actual": 2}),)):
        with pytest.raises(ValueError, match="final"):
            cal.evaluate_calibration(prepared, bad, as_of=end)
    with pytest.raises(ValueError, match="final"):
        cal.evaluate_calibration(prepared, final, as_of=plan.calibrated_at)
    assert cal.evaluate_calibration(prepared, final[::-1], as_of=end) == result


def test_development_refusals(monkeypatch: pytest.MonkeyPatch) -> None:
    model, frame, plan, labels = fixture(2)

    def fit(candidate: cal.CalibrationPlan, outcomes: tuple[Outcome, ...]) -> cal.Prepared:
        return cal.prepare_calibration(
            model, frame, candidate, fit_outcomes=labels[:29], calibration_outcomes=outcomes
        )

    valid = labels[30:39]
    late = valid[0].model_copy(
        update={"recorded_at": plan.calibrated_at + timedelta(microseconds=1)}
    )
    with monkeypatch.context() as patch:
        patch.setattr(Pipeline, "fit", lambda *args: pytest.fail("late label reached fit"))
        with pytest.raises(ValueError, match="calibration.*missing 1"):
            fit(plan, (late, *valid[1:]))
    with pytest.raises(ValueError, match="identity"):
        fit(plan, (*valid, labels[39]))
    with pytest.raises(ValueError, match="both classes"):
        fit(plan, tuple(r.model_copy(update={"actual": 1}) for r in valid))
    with pytest.raises(ValueError, match="missing 1, immature 0"):
        fit(plan, valid[:-1])
    with pytest.raises(ValueError, match="precede"):
        fit(plan.model_copy(update={"calibrated_at": labels[40].scored_at}), valid)
    with pytest.raises(ValueError, match="planned"):
        fit(plan.model_copy(update={"model_digest": "f" * 64}), valid)
    with pytest.raises(ValueError, match="selection"):
        fit(plan.model_copy(update={"selection_keys": (labels[29].key,)}), valid)
    frame.loc[29, "observed_at"] = labels[29].scored_at + timedelta(microseconds=1)
    with pytest.raises(ValueError, match="roster"):
        fit(plan, valid)
    frame.loc[29, "observed_at"] = labels[29].scored_at
    monkeypatch.setattr(cal, "probabilities", lambda model, data: np.full(len(data), 0.25))
    with pytest.raises(ValueError, match="distinct"):
        fit(plan, valid)


def test_failed_fit_has_no_retry_or_public_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    model, frame, plan, labels = fixture()

    def prepare() -> cal.Prepared:
        return cal.prepare_calibration(
            model, frame, plan, fit_outcomes=labels[:30], calibration_outcomes=labels[30:40]
        )

    calls = []

    def fail(*args: Any, **kwargs: Any) -> None:
        calls.append(1)
        raise RuntimeError("private_marker")

    expected = prepare()
    with monkeypatch.context() as patch:
        patch.setattr(IsotonicRegression, "fit", fail)
        with pytest.raises(ValueError, match="isotonic") as exc:
            prepare()
        assert "private_marker" not in "".join(traceback.format_exception(exc.value))
    assert calls == [1]
    assert prepare() == expected


@pytest.mark.parametrize("collapse", [True, False])
def test_effective_score_range(monkeypatch: pytest.MonkeyPatch, collapse: bool) -> None:
    """The estimator can treat adjacent floating point values as the same score."""
    model, frame, plan, labels = fixture(2)
    adjacent = np.nextafter(0.8, 1.0)

    def almost_equal(classifier: Any, data: pd.DataFrame) -> np.ndarray:
        if len(data) == 9:
            return np.array([0.8 if collapse else 0.2] * 3 + [0.8] * 3 + [adjacent] * 3)
        return np.full(len(data), adjacent)

    monkeypatch.setattr(cal, "probabilities", almost_equal)

    def prepare() -> cal.Prepared:
        return cal.prepare_calibration(
            model, frame, plan, fit_outcomes=labels[:29], calibration_outcomes=labels[30:39]
        )

    if collapse:
        with pytest.raises(ValueError, match="distinct"):
            prepare()
    else:
        support = prepare().support
        assert support.maximum == 0.8
        assert support.clipped == 10


@settings(max_examples=12, deadline=None)
@given(
    st.lists(
        st.sampled_from(["late", "retry", "fault", "unknown", "flip", "reverse"]),
        min_size=1,
        max_size=8,
    )
)
def test_frozen_predictions_survive_repeated_reviews(actions: list[str]) -> None:
    model, frame, plan, labels = fixture()
    prepared = cal.prepare_calibration(
        model, frame, plan, fit_outcomes=labels[:30], calibration_outcomes=labels[30:40]
    )
    end = labels[-1].recorded_at
    final = labels[40:]
    expected = cal.evaluate_calibration(prepared, final, as_of=end)
    for action in actions:
        rows = final
        if action == "fault":
            with pytest.raises(ValueError):
                cal.evaluate_calibration(prepared, (*final, labels[0]), as_of=end)
            continue
        if action == "reverse":
            rows = final[::-1]
        if action == "unknown":
            rows = ()
        if action == "flip":
            rows = tuple(r.model_copy(update={"actual": 1 - r.actual}) for r in final)
        if action == "late":
            rows = tuple(r.model_copy(update={"recorded_at": end + MINUTE}) for r in final)
        report = cal.evaluate_calibration(prepared, rows, as_of=end)
        assert (
            report.raw.matched
            == report.calibrated.matched
            == (0 if action in {"late", "unknown"} else 10)
        )
        if action in {"reverse", "retry"}:
            assert report == expected
    assert cal.evaluate_calibration(prepared, final, as_of=end) == expected


def test_late_outcomes_and_repeat_keys() -> None:
    from dataclasses import replace

    from examples.replay_opportunities import score_window, synthetic_panel

    start, rows = synthetic_panel("conversion", 0)
    args = (start, start + 31, 2)
    first = score_window(rows, *args)
    assert first == score_window(tuple(reversed(rows)), *args)
    with pytest.raises(ValueError):
        score_window(rows + rows[:1], *args)
    missing = rows[:-1]
    with pytest.raises(ValueError, match="roster"):
        score_window(missing, *args, expected=tuple(r.key for r in rows))
    late = (replace(rows[0], reported=start + 32), *rows[1:])
    assert score_window(late, *args)["selection"] is None
    assert score_window(late, start, start + 32, 2)["selection"] == first["selection"]
    perturbed = tuple(replace(r, candidate=0.5) if r.candidate is not None else r for r in rows)
    other = score_window(perturbed, *args)
    assert other["selection"]["reference"] == first["selection"]["reference"]
    assert other["selection"]["candidate"] != first["selection"]["candidate"]
