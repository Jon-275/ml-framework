"""Serial references for repeated hours, typed identities and late corrections."""

import random
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from itertools import chain
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
from ml_contracts import ColumnSpec, DatasetSpec, HistoryRecipe, SplitSpec
from ml_framework.data import split_dataset
from ml_framework.history import Fact, Query, build_history, build_recipe_history
from ml_framework.validation import InsufficientFoldsError, RowValues, Split, splits

PACIFIC = ZoneInfo("America/Los_Angeles")
START = datetime(2025, 11, 2, 6, 30, tzinfo=UTC)


def local(i: int) -> datetime:
    return (START + timedelta(hours=i)).astimezone(PACIFIC)


def positions(folds: list[Split]) -> list[tuple[list[int], list[int]]]:
    return [(fold.train.tolist(), fold.test.tolist()) for fold in folds]


@pytest.mark.parametrize(
    "zone,transition",
    [
        ("America/Los_Angeles", (2025, 11, 2, 9)),
        ("America/New_York", (2025, 11, 2, 6)),
        ("Europe/Berlin", (2025, 10, 26, 1)),
        ("Australia/Lord_Howe", (2025, 4, 5, 15)),
        ("America/Los_Angeles", (2025, 3, 9, 10)),
        ("Europe/Berlin", (2025, 3, 30, 1)),
    ],
)
def test_shuffled_periods_against_serial_reference(
    zone: str, transition: tuple[int, int, int, int]
) -> None:
    # Assign positions before converting to a local clock. Repeat each period twice.
    ticks = list(range(16)) * 2
    random.Random(107).shuffle(ticks)
    utc = [datetime(*transition, tzinfo=UTC) + timedelta(minutes=30 * (i - 8)) for i in ticks]
    wall = [t.astimezone(ZoneInfo(zone)) for t in utc]
    for horizon in range(4):
        for size in (None, 7, 8, 9):
            blocks = [(16 - size, 16)] if size else [(4, 8), (8, 12), (12, 16)]
            expected = [
                (
                    [i for i, t in enumerate(ticks) if t < start and t + horizon <= start],
                    [i for i, t in enumerate(ticks) if start <= t < end],
                )
                for start, end in blocks
            ]
            for times in [utc, wall]:
                observed = splits(
                    len(ticks), time=times, label_horizon=horizon, n_folds=3, test_size=size
                )
                assert positions(observed) == expected


def test_equal_instants_stay_together_but_the_repeated_hour_is_distinct() -> None:
    times = [local(i) for i in range(8)]
    assert times[2].hour == times[3].hour == 1 and times[2].fold != times[3].fold
    times.extend([times[i].astimezone(UTC) for i in (2, 3)])
    for axis in (
        times,
        np.array(times, dtype=object),
        pd.DatetimeIndex([t.astimezone(UTC) for t in times]).tz_convert(PACIFIC).to_numpy(),
    ):
        assert positions(splits(10, time=axis, label_horizon=1, test_size=5)) == [
            ([0, 1, 2, 8], [3, 4, 5, 6, 7, 9])
        ]
        assert positions(splits(10, time=axis, label_horizon=2, n_folds=2)) == [
            ([0, 1, 2, 8], [4, 5]),
            ([0, 1, 2, 3, 4, 8, 9], [6, 7]),
        ]


def test_snapshot_split_preserves_utc_membership_and_evidence() -> None:
    spec = DatasetSpec(
        dataset_id="times",
        primary_key=("id",),
        time_column="time",
        columns=(
            ColumnSpec(name="id", dtype="integer"),
            ColumnSpec(name="time", dtype="datetime"),
            ColumnSpec(name="amount", dtype="integer"),
        ),
        features=("amount",),
        split=SplitSpec(strategy="temporal", label_horizon=2),
    )
    dates = [
        datetime(2025, 11, 2, 9, tzinfo=UTC) + timedelta(minutes=30 * (i - 8)) for i in range(16)
    ]
    for zone in [UTC, PACIFIC]:
        df = pd.DataFrame(
            {"id": range(16), "time": [t.astimezone(zone) for t in dates], "amount": range(16)}
        )
        result = split_dataset(df.sample(frac=1, random_state=17), spec)
        assert result.train.id.tolist() == list(range(8))
        assert result.validation.id.tolist() == [9, 10, 11]
        assert result.test.id.tolist() == [13, 14, 15]
        assert result.digest == "7138fe0ba01d00a72f30b686afe0e4de8a03166f41cb3f146147a96cc2f12ff9"


def test_period_precision_and_homogeneous_inputs() -> None:
    stamps = np.arange(8).astype("datetime64[ns]")
    axes: list[RowValues] = [
        stamps,
        [pd.Timestamp(t, tz="UTC") for t in stamps],
        [datetime(2025, 1, 1) + timedelta(hours=t) for t in range(8)],
        [f"P{n}" for n in range(8)],
        range(8),
        list(range(2**63 - 4, 2**63 + 4)),
    ]
    for axis in axes:
        assert positions(splits(8, time=axis, label_horizon=2, n_folds=2)) == [
            ([0, 1, 2], [4, 5]),
            ([0, 1, 2, 3, 4], [6, 7]),
        ]


@pytest.mark.parametrize(
    "name,values",
    [
        ("time", [local(0), local(1).replace(tzinfo=None)]),
        ("time", [1, "private_marker"]),
        ("time", [1, np.nan]),
        ("time", np.array(["2025-01-01", "NaT"], dtype="datetime64[ns]")),
        ("groups", [1, None]),
        ("groups", [False, 0]),
        ("groups", [1, pd.NA]),
        ("groups", ["private_marker", np.nan]),
        ("groups", [[1], [2]]),
        ("groups", [1, ["private_marker"]]),
        ("time", [0, np.timedelta64(0, "D")]),
        ("time", np.ma.array([1, 2], mask=[True, False])),
        ("time", np.array(3)),
        ("time", [pd.NaT, local(1)]),
        ("time", [[0], [1]]),
    ],
)
def test_bad_axes_fail_before_feasibility(name: str, values: Any) -> None:
    with pytest.raises(ValueError) as err:
        splits(2, label_horizon=1, **{name: values})
    assert type(err.value) is ValueError
    assert name in str(err.value) and "private_marker" not in str(err.value)
    with pytest.raises(InsufficientFoldsError):
        splits(2, groups=["same", "same"], n_folds=2)


def test_mixed_group_ids_match_explicit_ranks_in_every_split_mode() -> None:
    # The order is numeric then textual. Adjacent large integers must stay distinct.
    keys = [np.int64(1), 2, 10, 2**63, 2**63 + 1, "01", "1", "2"]
    rows = [(i, t) for i in range(len(keys)) for t in range(12)]
    random.Random(11).shuffle(rows)
    ids = [keys[i] for i, _ in rows]
    ranks = [i for i, _ in rows]
    labels = [(t + i) % 2 for i, t in rows]
    ticks = [t for _, t in rows]
    for time in (None, ticks):
        for size in (None, 0.5):
            for y in (None, labels):
                options: dict[str, Any] = dict(
                    y=y, time=time, label_horizon=2 if time else 0, n_folds=2, test_size=size
                )
                expected = positions(splits(len(rows), groups=ranks, **options))
                cases: list[RowValues] = [ids, np.array(ids, dtype=object)]
                for groups in cases:
                    actual = splits(len(rows), groups=groups, **options)
                    assert positions(actual) == expected
                    for train, test in actual:
                        assert {ids[i] for i in train}.isdisjoint({ids[i] for i in test})
                        if time:
                            assert max(ticks[i] for i in train) + 2 <= min(ticks[i] for i in test)


def test_typed_groups_do_not_depend_on_first_appearance() -> None:
    for ids in [[1, "1", 2, "2"], ["2", 2, "1", 1]]:
        folds = splits(4, groups=ids, n_folds=4)
        assert [[ids[i] for i in f.test] for f in folds] == [[2], ["2"], [1], ["1"]]
        repeated = ids * 8
        group_time = splits(
            32, groups=repeated, time=np.repeat(np.arange(8), 4), label_horizon=2, n_folds=2
        )
        for fold, held, start in zip(group_time, ({2, "2"}, {1, "1"}), (4, 6), strict=True):
            assert set(fold.train) == {
                i for i, k in enumerate(repeated) if k not in held and i // 4 + 2 <= start
            }
            assert set(fold.test) == {
                i for i, k in enumerate(repeated) if k in held and start <= i // 4 < start + 2
            }


def test_history_matches_serial_typed_join_across_reordered_batches() -> None:
    raw: list[tuple[int | str, int, int, int | None]] = [
        (1, 1, 2, 10),
        (1, 1, 3, 20),
        ("1", 1, 3, 30),
        (1, 4, 1, 40),
        (1, 1, 5, 50),
        (1, 4, 6, None),
    ]
    facts = [
        Fact(entity=(k,), feature="value", effective_at=local(e), known_at=local(a), value=v)
        for k, e, a, v in raw
    ]
    queries = [
        Query(key=(k, t), entity=(k,), cutoff=local(t)) for k in (1, "1", "01") for t in range(8)
    ]
    baseline = build_history(queries, facts, features=("value", "missing"), source_revision="panel")
    for seed in range(6):
        rng = random.Random(seed)
        rng.shuffle(facts)
        rng.shuffle(queries)
        batches = chain(facts[3:], facts[:3])
        history = build_history(
            iter(queries), batches, features=("value", "missing"), source_revision="panel"
        )
        assert history.digest == baseline.digest
        for row, query in zip(history.rows, queries, strict=True):
            assert row.query == query and row.matches[1] is None
            key, tick = query.key
            assert isinstance(tick, int)
            candidates = [(e, a, v) for k, e, a, v in raw if k == key and e <= tick and a <= tick]
            match = row.matches[0]
            if not candidates:
                assert match is None
            else:
                e, a, v = max(candidates, key=lambda x: x[:2])
                assert match and match.entity == (key,) and match.value == v
                assert match.effective_at == START + timedelta(hours=e)
                assert match.known_at == START + timedelta(hours=a)


def test_ambiguous_or_interrupted_batch_cannot_replace_a_prior_replay() -> None:
    recipe = HistoryRecipe(
        source_revision="panel",
        observation_key=("integer",),
        entity_key=("integer",),
        features=("value",),
        absent="keep",
        null="keep",
    )
    query = Query(key=(0,), entity=(1,), cutoff=local(3))
    fact = Fact(entity=(1,), feature="value", effective_at=local(2), known_at=local(3), value=10)
    future = Fact(
        entity=(1,), feature="unused", effective_at=local(4), known_at=local(5), value=None
    )

    def build(records: Iterator[Fact], expected: str | None = None) -> str:
        return build_recipe_history(
            [query], records, recipe=recipe, source_revision="panel", expected_digest=expected
        ).digest

    saved = build(iter([fact, future]))
    for version in [fact, future]:
        for value in [version.value, "private_marker"]:
            alias = version.model_copy(
                update={"known_at": version.known_at.astimezone(PACIFIC), "value": value}
            )
            for pair in [(alias, version), (version, alias)]:
                with pytest.raises(ValueError, match="ambiguous feature version") as err:
                    build(chain([pair[0]], [pair[1]]), saved)
                assert "private_marker" not in str(err.value)
    with pytest.raises(ValueError, match="duplicate observation key"):
        build_history([query, query], [fact], features=("value",), source_revision="panel")
    with pytest.raises(ValueError, match="key"):
        build(iter([fact, future.model_copy(update={"entity": ("1",)})]), saved)

    def interrupted() -> Iterator[Fact]:
        yield fact
        raise OSError("input interrupted")

    with pytest.raises(OSError, match="interrupted"):
        build(interrupted(), saved)
    assert build(iter([future, fact]), saved) == saved


@pytest.mark.parametrize("name", ["time", "groups"])
def test_partial_orders_and_overflowing_periods_are_rejected(name: str) -> None:
    # NumPy can rank repeated frozensets differently, or wrap 1500 into 2084.
    cases: list[RowValues] = [
        [frozenset({1}), frozenset({2})] * 2,
        [
            np.datetime64("9999"),
            np.datetime64("2024-01-01", "ns"),
            np.datetime64("2025"),
            np.datetime64("9999"),
        ],
        [np.datetime64("1500"), np.datetime64("2000-01-01", "ns"), np.datetime64("1900")],
    ]
    for values in cases:
        with pytest.raises(ValueError, match=name) as err:
            splits(
                len(values),
                label_horizon=1,
                test_size=0.5,
                time=values if name == "time" else None,
                groups=values if name == "groups" else None,
            )
        assert type(err.value) is ValueError


def test_lossless_mixed_resolutions_stay_usable() -> None:
    times = [
        np.datetime64("2000"),
        np.datetime64("2000-01-01", "ns"),
        np.datetime64("2000-01-01T00:00:00.000000001", "ns"),
        np.datetime64("2001"),
    ]
    assert positions(splits(4, time=times, label_horizon=1, test_size=2)) == [([0, 1], [2, 3])]


@pytest.mark.parametrize("name", ["time", "groups"])
def test_truncated_sequence_is_not_a_shortage_of_valid_folds(name: str) -> None:
    class Truncated(list[int]):
        def __len__(self) -> int:
            return 4

    with pytest.raises(ValueError, match=name) as err:
        splits(
            4,
            label_horizon=1,
            test_size=0.25,
            time=Truncated([0]) if name == "time" else None,
            groups=Truncated([0]) if name == "groups" else None,
        )
    assert type(err.value) is ValueError


@pytest.mark.parametrize("size", [0.25, 3])
@pytest.mark.parametrize("horizon", [2, 3])
def test_temporal_holdout_selects_groups_without_labels(size: float | int, horizon: int) -> None:
    groups = np.tile(np.arange(8), 12)
    time = np.repeat(np.arange(12), 8)
    labels = (time + groups) % 2
    changed = labels.copy()
    future = time >= 9
    changed[future] = np.random.default_rng(0).permutation(labels[future])
    opaque = labels.astype(object)
    opaque[future] = "private_marker"
    held = np.isin(groups, [3, 4])
    train = ~held & (time + horizon <= 9)
    test = held & future
    for y in (None, labels, changed, groups % 2, opaque):
        (fold,) = splits(
            len(time),
            groups=groups,
            time=time,
            y=y,
            test_size=size,
            label_horizon=horizon,
            random_state=42,
        )
        np.testing.assert_array_equal(fold.train, np.flatnonzero(train))
        np.testing.assert_array_equal(fold.test, np.flatnonzero(test))
        if horizon == 3:
            assert np.median((10 * time + groups)[fold.train]) == 33.5


def test_group_only_holdout_still_stratifies() -> None:
    groups = np.tile(np.arange(8), 12)
    (plain,) = splits(len(groups), groups=groups, test_size=0.25)
    (stratified,) = splits(len(groups), groups=groups, y=groups % 2, test_size=0.25)
    assert set(groups[plain.test]) == {3, 4}
    assert set(groups[stratified.test]) == {6, 7}


def test_temporal_holdout_cannot_rescue_an_empty_side_using_labels() -> None:
    groups = [0, 0, 1, 1]
    for labels in (None, groups):
        with pytest.raises(InsufficientFoldsError, match="empty side"):
            splits(4, time=[1, 1, 0, 0], groups=groups, y=labels, label_horizon=1, test_size=1)
    with pytest.raises(ValueError, match="y has 3 entries") as err:
        splits(4, time=[1, 1, 0, 0], groups=groups, y=[0, 0, 1], label_horizon=1, test_size=1)
    assert type(err.value) is ValueError


@pytest.mark.parametrize("size", [None, 3])
def test_time_splits_do_not_convert_labels(size: int | None) -> None:
    periods = np.repeat(np.arange(12), 8)
    groups = np.tile(np.arange(8), 12)
    labels = [b"\xff"] * 95 + ["unknown"]
    baseline = splits(96, time=periods, groups=groups, label_horizon=1, test_size=size)
    actual = splits(96, time=periods, groups=groups, y=labels, label_horizon=1, test_size=size)
    assert positions(actual) == positions(baseline)


def test_deferred_outcomes_stay_unread() -> None:
    class Deferred(list[int]):
        def __iter__(self) -> Iterator[int]:
            raise AssertionError("outcomes unavailable")

        def __getitem__(self, index: Any) -> Any:
            raise AssertionError("outcomes unavailable")

    labels = Deferred([0, 1, 0, 1])
    actual = splits(
        4, time=[0, 0, 1, 1], groups=[0, 1, 0, 1], y=labels, label_horizon=1, test_size=1
    )
    assert positions(actual) == [([0], [3])]
