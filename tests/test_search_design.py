"""Executable review of the frozen synthetic search. No production trial ledger."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from time import monotonic
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from ml_contracts import ColumnSpec, DatasetSpec, SplitSpec
from ml_delivery.models import public_model
from ml_framework import algorithm_catalog, training_steps, validation
from ml_framework.data import split_dataset, table_digest
from ml_framework.tabular import make_regressor, regression_values
from sklearn.pipeline import Pipeline

START = datetime(2026, 1, 1, tzinfo=UTC)
ALPHAS = (1.0, 0.001, 100.0)
LIMIT = 60.0
SCORED = (5, 6, 7, 8, 9, 10)
FOLDS = (((0, 1, 2, 3), (5, 6, 7)), ((0, 1, 2, 3, 4, 5, 6), (8, 9, 10)))
TIME = ColumnSpec(name="at", dtype="datetime")
SPLIT = SplitSpec(strategy="temporal", label_horizon=2)
ROSTER = DatasetSpec(
    dataset_id="search-roster",
    columns=(TIME, ColumnSpec(name="period", dtype="integer")),
    primary_key=("at",),
    features=("period",),
    time_column="at",
    split=SPLIT,
)
DATA = DatasetSpec(
    dataset_id="search-panel",
    columns=(
        TIME,
        ColumnSpec(name="x", dtype="float"),
        ColumnSpec(name="y", dtype="float", availability="after_outcome"),
    ),
    primary_key=("at",),
    features=("x",),
    target="y",
    time_column="at",
    split=SPLIT,
)
type Errors = list[tuple[int, float]]
type Clock = Callable[[], float]


type Fold = tuple[tuple[int, ...], tuple[int, ...]]
type Trial = Callable[[int, Clock], Errors]


@dataclass
class Development:
    """Synthetic source with a read audit and no reserved features or outcomes."""

    reads: list[int] = field(default_factory=list)

    def read(self, period: int) -> tuple[datetime, float, float]:
        self.reads.append(period)
        if period not in range(11):
            raise AssertionError("reserved read")
        return START + timedelta(days=period), float(period), float(period)


def prepare(source: Development, folds: tuple[Fold, ...] = FOLDS) -> Trial:
    """Check the target-free roster before copying development rows into the search."""
    roster = pd.DataFrame(
        {"at": [START + timedelta(days=i) for i in range(20)], "period": range(20)}
    )
    outer = split_dataset(roster, ROSTER)
    assert outer.digest == "c6aa8485cffb5509365655b5491c43f6b9840c37ac0ed10c07723282ca26f0cf"
    assert outer.train.period.tolist() == list(range(11))
    assert outer.validation.period.tolist() == [12, 13, 14]
    assert outer.test.period.tolist() == [16, 17, 18, 19]
    inner = validation.splits(11, time=outer.train.period.tolist(), label_horizon=2, n_folds=2)
    actual = tuple((tuple(f.train.tolist()), tuple(f.test.tolist())) for f in inner)
    if folds != actual or folds != FOLDS:
        raise ValueError("changed fold")
    for train, valid in folds:
        last_fit = outer.train["at"].iloc[max(train)]
        last_score = outer.train["at"].iloc[max(valid)]
        assert last_fit + timedelta(hours=36) < outer.train["at"].iloc[min(valid)]
        assert last_score + timedelta(hours=36) < outer.validation["at"].iloc[0]
    panel = pd.DataFrame(
        [source.read(int(i)) for i in outer.train.period], columns=["at", "x", "y"]
    )
    if panel["at"].tolist() != outer.train["at"].tolist():
        raise ValueError("changed development keys or order")
    if (
        table_digest(panel, DATA)
        != "a0ff4edd4efa1d257c831d5d529578b669a709380b60361e37c13823280ec574"
    ):
        raise ValueError("changed development data")

    model = public_model(DATA, "ridge")
    assert model.digest() == "a337ca5a3328169a272327d0458efe2d9fbd41ee3b0ac1bf8fba166522dced34"
    space = algorithm_catalog.search_space("ridge", "regression")
    choices = [space.defaults(), *space.grid(points=2)]
    assert choices == [{"estimator__alpha": alpha} for alpha in ALPHAS]

    def trial(ordinal: int, remaining: Clock) -> Errors:
        """Only the scorer holds the fold labels. The estimator gets separate copies."""
        errors: Errors = []
        alpha = choices[ordinal]["estimator__alpha"]
        for train, valid in folds:
            if remaining() <= 0:
                raise TimeoutError
            fit = panel.loc[list(train)].copy()
            inputs = panel.loc[list(valid), ["x"]].copy()
            predicted = predict(alpha, fit, inputs, remaining)
            for i, value in zip(valid, predicted, strict=True):
                errors.append((i, abs(panel.y.iloc[i] - value)))
        return errors

    return trial


def predict(
    alpha: object, train: pd.DataFrame, inputs: pd.DataFrame, remaining: Clock
) -> list[float]:
    """Fit a fresh pipeline using only the training rows of this fold."""
    from ml_contracts import AlgorithmSpec

    spec = public_model(DATA, "ridge").algorithm.model_dump()
    spec["parameters"]["alpha"] = alpha
    model = make_regressor(AlgorithmSpec.model_validate(spec), DATA)
    y = train.y.to_numpy(dtype=np.float64)
    if remaining() <= 0:
        raise TimeoutError
    training_steps.fit_features(training_steps.features(train, DATA), lambda x: model.fit(x, y))
    if remaining() <= 0:
        raise TimeoutError
    return [float(v) for v in regression_values(model, inputs)]


def pooled(errors: Errors) -> float:
    """Require a complete one-to-one match before pooling absolute errors."""
    if sorted(key for key, _ in errors) != list(SCORED):
        raise ValueError("invalid score keys")
    if any(not math.isfinite(v) or v < 0 for _, v in errors):
        raise ValueError("invalid absolute error")
    return math.fsum(value for _, value in errors) / len(SCORED)


@dataclass(frozen=True)
class Attempt:
    ordinal: int
    state: str
    score: float | None = None


def dispatch(trial: Trial, now: Clock) -> list[Attempt]:
    """Rehearse the start and deadline rules in memory without durable resumption."""
    deadline = now() + LIMIT
    attempts: list[Attempt] = []

    def remaining() -> float:
        return deadline - now()

    for ordinal in range(len(ALPHAS)):
        if remaining() <= 0:
            break
        attempts.append(Attempt(ordinal, "started"))
        try:
            value = pooled(trial(ordinal, remaining))
            result = Attempt(ordinal, "completed", value)
        except InterruptedError:
            result = Attempt(ordinal, "interrupted")
        except TimeoutError:
            result = Attempt(ordinal, "timed out")
        except (ValueError, OverflowError):
            result = Attempt(ordinal, "failed")
        attempts[-1] = Attempt(ordinal, "timed out") if remaining() <= 0 else result
    return attempts


def select(attempts: Sequence[Attempt]) -> int | None:
    """Rank eligible candidates by score then frozen ordinal."""
    eligible = [
        (a.score, a.ordinal) for a in attempts if a.score is not None and a.state == "completed"
    ]
    return min(eligible)[1] if eligible else None


def test_frozen_search() -> None:
    """Run all candidates and verify every keyed prediction against independent arithmetic."""
    source = Development()
    trace: list[tuple[int, ...]] = []
    original = Pipeline.fit
    score = Pipeline.predict
    observations: list[tuple[tuple[int, ...], list[float]]] = []

    trial = prepare(source)
    by_candidate: dict[int, Errors] = {}

    def recorded(ordinal: int, remaining: Clock) -> Errors:
        errors = trial(ordinal, remaining)
        by_candidate[ordinal] = errors.copy()
        return errors

    def observe_predictions(model: Pipeline, rows: pd.DataFrame) -> object:
        assert rows.columns.tolist() == ["x"]
        values = score(model, rows)
        observations.append((tuple(rows.index), values.tolist()))
        return values

    def observe(model: Pipeline, frame: pd.DataFrame, *args: object, **kwargs: object) -> Pipeline:
        if "estimator" in model.named_steps:
            assert frame.columns.tolist() == ["x"]
            trace.append(tuple(frame.index))
            assert isinstance(args[0], np.ndarray)
            assert np.array_equal(frame.x.to_numpy(), args[0])
        return original(model, frame, *args, **kwargs)

    with (
        patch.object(Pipeline, "fit", observe),
        patch.object(Pipeline, "predict", observe_predictions),
    ):
        attempts = dispatch(recorded, monotonic)
    assert source.reads == list(range(11))
    assert trace == [train for _ in ALPHAS for train, _ in FOLDS]
    assert [a.state for a in attempts] == ["completed"] * 3
    assert [keys for keys, _ in observations] == [valid for _ in ALPHAS for _, valid in FOLDS]
    baseline = [abs(i - float(np.median(train))) for train, valid in FOLDS for i in valid]
    assert sum(baseline) / 6 == 5.25
    for attempt, alpha in zip(attempts, ALPHAS, strict=True):
        expected = []
        errors = by_candidate[attempt.ordinal]
        assert tuple(key for key, _ in errors) == SCORED
        keyed = dict(errors)
        for fold_index, (train, valid) in enumerate(FOLDS):
            observed = observations[2 * attempt.ordinal + fold_index][1]
            n = len(train)
            mean = sum(train) / n
            for i, actual in zip(valid, observed, strict=True):
                prediction = mean + (i - mean) * n / (n + alpha)
                assert actual == pytest.approx(prediction, abs=1e-12, rel=0)
                assert keyed[i] == pytest.approx(abs(i - prediction), abs=1e-12, rel=0)
                expected.append(abs(i - prediction))
        assert attempt.score == pytest.approx(sum(expected) / 6, abs=1e-12, rel=0)
    assert select(attempts) == 1


@pytest.mark.parametrize("bad", [4, 11, 12, 15, 16, 19])
def test_swapped_key_refused_before_fit(bad: int) -> None:
    """Replacing a validation key with a gap or reserved key must stop the trial."""
    source = Development()
    with patch.object(Pipeline, "fit", side_effect=AssertionError("early fit")):
        with pytest.raises(ValueError, match="fold"):
            prepare(source, ((FOLDS[0][0], (5, bad, 7)), FOLDS[1]))
    assert not source.reads
    with pytest.raises(AssertionError, match="reserved"):
        source.read(16)


def test_bad_scores_and_ties() -> None:
    """A partial candidate cannot win. Completion order never breaks a tie."""
    valid = [(i, float(i)) for i in SCORED]
    assert pooled(valid) == 7.5
    for bad in [
        valid[:-1],
        valid + [valid[0]],
        valid[1:] + [valid[1]],
        valid[1:] + [(11, 5.0)],
        valid[1:] + [(5, float("nan"))],
        valid[1:] + [(5, float("inf"))],
    ]:
        with pytest.raises(ValueError):
            pooled(bad)
    a, b, c = dispatch(lambda ordinal, remaining: valid, lambda: 0.0)
    assert select([c, b, a]) == 0


@given(
    st.lists(
        st.sampled_from(["completed", "failed", "interrupted", "timed out"]), min_size=3, max_size=3
    )
)
def test_charge_before_work(events: list[str]) -> None:
    """Count each start once and never reuse a spent slot."""
    elapsed = 0.0
    starts = []

    def trial(ordinal: int, remaining: Clock) -> Errors:
        nonlocal elapsed
        starts.append(ordinal)
        if events[ordinal] == "failed":
            raise ValueError("unusable fold")
        if events[ordinal] == "interrupted":
            raise InterruptedError
        if events[ordinal] == "timed out":
            elapsed = LIMIT
        return [(i, float(ordinal)) for i in SCORED]

    attempts = dispatch(trial, lambda: elapsed)
    stop = events.index("timed out") + 1 if "timed out" in events else 3
    assert [a.state for a in attempts] == events[:stop]
    assert starts == list(range(stop))
    assert select(attempts) == next(
        (i for i, e in enumerate(events[:stop]) if e == "completed"), None
    )
    assert sum(Counter(a.state for a in attempts).values()) + (3 - stop) == 3


def test_changed_value_cannot_keep_the_same_plan() -> None:
    """Changing a label leaves roster membership intact but invalidates the content."""

    class Revised(Development):
        def read(self, period: int) -> tuple[datetime, float, float]:
            at, x, y = super().read(period)
            return at, x, y + float(period == 6)

    with pytest.raises(ValueError, match="development data"):
        prepare(Revised())


def test_elapsed_budget_refuses_later_folds_and_candidates() -> None:
    """Exhaust the shared clock during a fit and reject its partial result."""
    source = Development()
    trial = prepare(source)
    elapsed = 0.0
    original = Pipeline.fit

    def slow(model: Pipeline, *args: object, **kwargs: object) -> Pipeline:
        nonlocal elapsed
        fitted = original(model, *args, **kwargs)
        elapsed = LIMIT
        return fitted

    with (
        patch.object(Pipeline, "fit", slow),
        patch.object(Pipeline, "predict", side_effect=AssertionError("late scoring")) as score,
    ):
        attempts = dispatch(trial, lambda: elapsed)
    assert attempts == [Attempt(0, "timed out")]
    assert score.call_count == 0 and select(attempts) is None
    assert source.reads == list(range(11))


def test_swapped_source_rows_cannot_move_the_fold_boundary() -> None:
    """The content digest sorts by key. Selection by position also requires exact order."""

    class Swapped(Development):
        def read(self, period: int) -> tuple[datetime, float, float]:
            return super().read({0: 10, 10: 0}.get(period, period))

    with pytest.raises(ValueError, match="development keys"):
        prepare(Swapped())
