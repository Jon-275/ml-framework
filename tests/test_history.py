"""Point-in-time evidence must survive corrections and source reordering."""

from datetime import UTC, datetime, timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st
from ml_framework.history import Fact, Query, build_history


def at(hour: int) -> datetime:
    return datetime(2025, 1, 1, tzinfo=UTC) + timedelta(hours=hour)


def observation(hour: int) -> Query:
    return Query(key=("001", hour), entity=("east", 1), cutoff=at(hour))


def fact(start: int, known: int, value: int | None) -> Fact:
    return Fact(
        entity=("east", 1), feature="usage", effective_at=at(start), known_at=at(known), value=value
    )


def test_corrections_and_nulls() -> None:
    queries = tuple(observation(i) for i in (6, 2, 0, 3, 4, 5))
    facts = (
        fact(1, 2, 10),
        fact(1, 3, 15),
        fact(4, 1, 20),
        fact(1, 5, 30),
        fact(4, 6, None),
        fact(5, 5, 99).model_copy(update={"entity": ("east", "1")}),
        fact(5, 5, 99).model_copy(update={"entity": ("west", 1)}),
    )
    result = build_history(queries, facts, features=("usage", "price"), source_revision="r1")
    assert [row.query for row in result.rows] == list(queries)
    assert [row.matches[0] for row in result.rows] == [
        facts[4],
        facts[0],
        None,
        facts[1],
        facts[2],
        facts[2],
    ]
    assert all(row.matches[1] is None for row in result.rows)
    assert (
        result.digest
        == build_history(
            reversed(queries), reversed(facts), features=("usage", "price"), source_revision="r1"
        ).digest
    )
    assert (
        result.digest
        != build_history(queries, facts, features=("usage", "price"), source_revision="r2").digest
    )
    future = build_history(
        queries, (*facts, fact(1, 7, 42)), features=("usage", "price"), source_revision="r1"
    )
    assert future.rows == result.rows and future.digest != result.digest


def test_reject_ambiguity_and_incomplete_identity() -> None:
    query = observation(2)
    item = fact(1, 2, 1)
    for queries, facts in [
        ((query, query), (item,)),
        ((query,), (item, fact(1, 2, 8))),
        ((query,), (item.model_copy(update={"entity": ("east",)}),)),
        ((query,), (item.model_copy(update={"entity": ("east", True)}),)),
        ((query,), (item.model_copy(update={"entity": ("east", " ")}),)),
        ((query.model_copy(update={"cutoff": datetime(2025, 1, 1)}),), (item,)),
    ]:
        with pytest.raises(ValueError):
            build_history(queries, facts, features=("usage",), source_revision="r1")


@given(st.lists(st.tuples(st.integers(0, 9), st.integers(0, 9)), unique=True, max_size=25))
def test_matches_independent_filtering(points: list[tuple[int, int]]) -> None:
    queries = [observation(i) for i in range(10)]
    facts = [fact(a, b, i) for i, (a, b) in enumerate(points)]
    history = build_history(queries, facts, features=("usage",), source_revision="r1")
    for row, query in zip(history.rows, queries, strict=True):
        visible = [
            f for f in facts if f.effective_at <= query.cutoff and f.known_at <= query.cutoff
        ]
        assert row.matches == (
            max(visible, key=lambda f: (f.effective_at, f.known_at), default=None),
        )


def test_submicrosecond_json_cannot_advance_visibility() -> None:
    raw = fact(1, 2, 5).model_dump_json().replace("02:00:00Z", "02:00:00.0000001Z")
    with pytest.raises(ValueError):
        Fact.model_validate_json(raw)


def test_reject_invalid_offset_instead_of_normalizing() -> None:
    raw = fact(1, 2, 5).model_dump_json().replace("02:00:00Z", "02:00:00+00:99")
    with pytest.raises(ValueError):
        Fact.model_validate_json(raw)
