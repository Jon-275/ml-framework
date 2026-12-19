"""Recipe replay, interrupted reads and an independent historical window join."""

import json
import random
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ml_contracts import HistoryRecipe, canonical_digest, load_contract, schema_document
from ml_contracts.cli import main
from ml_framework.history import Fact, Query, build_history, build_recipe_history

START = datetime(2025, 1, 1, tzinfo=UTC)
ACCOUNT = ("west", "0042")
RECIPE = HistoryRecipe(
    source_revision="usage-v3",
    observation_key=("integer",),
    entity_key=("string", "string"),
    features=("sessions",),
    absent="keep",
    null="keep",
)
QUERIES = tuple(Query(key=(day,), entity=ACCOUNT, cutoff=START.replace(day=day)) for day in (3, 5))
FACTS = tuple(
    Fact(
        entity=ACCOUNT,
        feature="sessions",
        effective_at=START,
        known_at=START.replace(day=day),
        value=count,
    )
    for day, count in [(2, 10), (5, 18)]
)


def interrupted[T](item: T) -> Iterator[T]:
    yield item
    raise OSError("read interrupted")


@settings(max_examples=25, deadline=None)
@given(
    st.lists(
        st.sampled_from(["queries", "facts", "revision", "duplicate", "reverse"]),
        min_size=1,
        max_size=8,
    )
)
def test_retry_after_faults(events: list[str]) -> None:
    original = build_recipe_history(QUERIES, FACTS, recipe=RECIPE, source_revision="usage-v3")
    for event in events:
        if event == "reverse":
            replay = build_recipe_history(
                reversed(QUERIES),
                reversed(FACTS),
                recipe=RECIPE,
                source_revision="usage-v3",
                expected_digest=original.digest,
            )
            assert replay.history.rows == original.history.rows[::-1]
            assert replay.digest == original.digest
        elif event == "duplicate":
            with pytest.raises(ValueError, match="ambiguous"):
                build_recipe_history(
                    QUERIES, (*FACTS, FACTS[0]), recipe=RECIPE, source_revision="usage-v3"
                )
        elif event == "revision":
            with pytest.raises(ValueError, match="revision"):
                build_recipe_history(
                    interrupted(QUERIES[0]),
                    interrupted(FACTS[0]),
                    recipe=RECIPE,
                    source_revision="wrong",
                )
        else:
            with pytest.raises(OSError, match="interrupted"):
                build_recipe_history(
                    interrupted(QUERIES[0]) if event == "queries" else QUERIES,
                    interrupted(FACTS[0]) if event == "facts" else FACTS,
                    recipe=RECIPE,
                    source_revision="usage-v3",
                )
    assert (
        build_recipe_history(
            iter(QUERIES),
            iter(FACTS),
            recipe=RECIPE,
            source_revision="usage-v3",
            expected_digest=original.digest,
        )
        == original
    )


def test_legacy_history_and_guide() -> None:
    legacy = build_history(QUERIES, FACTS, features=("sessions",), source_revision="usage-v3")
    assert legacy.digest == "81be48fc948f5072c580a4837bb4a71d8b0e69fd54af268dfd1e3c7e06e5ad95"
    assert [row.matches for row in legacy.rows] == [(FACTS[0],), (FACTS[1],)]
    mixed = (
        QUERIES[0],
        Query(key=("5", "extra"), entity=("west", 42), cutoff=START.replace(day=5)),
    )
    assert build_history(
        mixed, FACTS, features=("sessions",), source_revision="usage-v3"
    ).digest == ("36865f885d02856fed72c657a351d1341573c4419c267578cb2fa20efacdab77")
    assert (
        build_recipe_history(QUERIES, FACTS, recipe=RECIPE, source_revision="usage-v3").history
        == legacy
    )


def test_contract_roundtrip_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    payload = RECIPE.model_dump_json()
    assert load_contract("history-recipe", payload) == RECIPE
    assert (
        json.loads(schema_document("history-recipe"))["$id"]
        == "urn:ml-platform:contracts:history-recipe:0.1.0"
    )
    with pytest.raises(ValueError, match="duplicate JSON"):
        load_contract("history-recipe", '{"absent":"reject",' + payload[1:])
    with pytest.raises(ValueError):
        HistoryRecipe.model_validate(json.loads(payload))
    path = tmp_path / "recipe.json"
    path.write_text(payload)
    assert main(["validate", "history-recipe", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["digest"] == RECIPE.digest()
    for field, value in [
        ("features", []),
        ("entity_key", []),
        ("observation_key", ["float"]),
        ("features", ["x", "x"]),
        ("source_revision", " "),
        ("schema_version", "9.9.9"),
        ("method", "unapproved"),
        ("null", "fill"),
        ("absent", "private_marker"),
        ("private_marker", 123),
    ]:
        path.write_text(json.dumps({**json.loads(payload), field: value}))
        assert main(["validate", "history-recipe", str(path)]) == 1
        output = capsys.readouterr()
        assert not output.out and "private_marker" not in output.err
        assert not json.loads(output.err)["valid"]


@pytest.mark.parametrize("part", ["key", "entity", "fact"])
@pytest.mark.parametrize(
    "invalid", [("private_marker",), (True,), (1, 1), ("west", 42), (), ("west", True)]
)
def test_validate_all_keys(part: str, invalid: tuple[object, ...]) -> None:
    query, fact = QUERIES[0], FACTS[1]
    if part == "fact":
        fact = fact.model_copy(update={"entity": invalid, "feature": "unrequested"})
    else:
        query = query.model_copy(update={part: invalid})
    with pytest.raises(ValueError) as caught:
        build_recipe_history([query], [fact], recipe=RECIPE, source_revision="usage-v3")
    assert "private_marker" not in str(caught.value)


def test_evidence_binds_inputs_recipe_and_selected_output() -> None:
    result = build_recipe_history(QUERIES, FACTS, recipe=RECIPE, source_revision="usage-v3")
    changed = RECIPE.model_copy(update={"null": "reject"})
    strict = build_recipe_history(QUERIES, FACTS, recipe=changed, source_revision="usage-v3")
    assert strict.history == result.history and strict.selection_digest == result.selection_digest
    assert strict.recipe.digest() != RECIPE.digest() and strict.digest != result.digest
    with pytest.raises(ValueError):
        build_recipe_history(
            QUERIES,
            FACTS,
            recipe=RECIPE.model_copy(update={"absent": "ignore"}),
            source_revision="usage-v3",
        )
    for update in ({"known_at": START.replace(day=6)}, {"feature": "unrequested"}):
        new = (*FACTS, FACTS[0].model_copy(update=update))
        later = build_recipe_history(QUERIES, new, recipe=RECIPE, source_revision="usage-v3")
        assert later.history.rows == result.history.rows
        assert later.history.digest != result.history.digest and later.digest != result.digest
        assert later.selection_digest == result.selection_digest
        with pytest.raises(ValueError, match="digest"):
            build_recipe_history(
                QUERIES,
                new,
                recipe=RECIPE,
                source_revision="usage-v3",
                expected_digest=result.digest,
            )
    identities = set()
    for features in [("sessions", "missing"), ("missing", "sessions")]:
        recipe = RECIPE.model_copy(update={"features": features})
        r = build_recipe_history(QUERIES, FACTS, recipe=recipe, source_revision="usage-v3")
        assert r.history.rows[0].matches[features.index("sessions")] == FACTS[0]
        identities.add(r.digest)
    assert len(identities) == 2 and result.digest not in identities
    revision = RECIPE.model_copy(update={"source_revision": "usage-v4"})
    corrected = build_recipe_history(QUERIES, FACTS, recipe=revision, source_revision="usage-v4")
    assert corrected.history.rows == result.history.rows
    assert corrected.digest != result.digest
    assert corrected.selection_digest == result.selection_digest


def at(tick: int) -> datetime:
    return START + timedelta(microseconds=tick)


def test_late_correction_null_and_absence() -> None:
    queries = [Query(key=(t,), entity=ACCOUNT, cutoff=at(t)) for t in (0, 2, 3, 4, 5, 6)]
    facts = [
        Fact(entity=ACCOUNT, feature="sessions", effective_at=at(e), known_at=at(k), value=v)
        for e, k, v in [(1, 2, 10), (1, 3, 15), (4, 1, 20), (1, 5, 30), (4, 6, None)]
    ]
    result = build_recipe_history(queries, facts, recipe=RECIPE, source_revision="usage-v3")
    assert [row.matches[0] for row in result.history.rows] == [
        None,
        facts[0],
        facts[1],
        facts[2],
        facts[2],
        facts[4],
    ]
    for absent, null in [("reject", "keep"), ("keep", "reject"), ("reject", "reject")]:
        policy = RECIPE.model_copy(update={"absent": absent, "null": null})
        with pytest.raises(ValueError) as caught:
            build_recipe_history(queries, facts, recipe=policy, source_revision="usage-v3")
        assert ("absent=1" in str(caught.value)) == (absent == "reject")
        assert ("null=1" in str(caught.value)) == (null == "reject")
        assert "0042" not in str(caught.value)
        if absent == "keep":
            empty = build_recipe_history(queries, [], recipe=policy, source_revision="usage-v3")
            assert all(row.matches == (None,) for row in empty.history.rows)
        if null == "keep":
            build_recipe_history(queries[1:], facts, recipe=policy, source_revision="usage-v3")


def test_replay_matches_independent_window_join() -> None:
    rng = random.Random(224)
    observations = [
        (i, region, n, tick)
        for i, (region, n, tick) in enumerate(
            (region, n, tick)
            for region in ["north", "south"]
            for n in [1, 2, 3]
            for tick in range(-1, 25)
        )
    ]
    names = ("balance", "score", "no_records")
    versions = [
        (region, n, name, eff, known, rng.choice((None, 0, 22, 30)))
        for region in ["north", "south"]
        for n in [1, 2]
        for name in names[:2]
        for eff, known in rng.sample([(a, b) for a in range(25) for b in range(25)], 50)
    ]
    rng.shuffle(versions)
    rng.shuffle(observations)
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("""
        CREATE TABLE q(id INT, region TEXT, n INT, cutoff INT);
        CREATE TABLE f(region TEXT, n INT, name TEXT, eff INT, known INT, val INT);
        CREATE TABLE features(name TEXT);
        """)
        db.executemany("INSERT INTO q VALUES (?,?,?,?)", observations)
        db.executemany("INSERT INTO f VALUES (?,?,?,?,?,?)", versions)
        db.executemany("INSERT INTO features VALUES (?)", [(name,) for name in names])
        expected = {
            (i, name): None
            if eff is None
            else Fact(
                entity=(region, n),
                feature=name,
                effective_at=at(eff),
                known_at=at(known),
                value=val,
            )
            for i, region, n, name, eff, known, val in db.execute("""
            SELECT id, region, n, name, eff, known, val FROM (
            SELECT q.id, q.region, q.n, features.name, f.eff, f.known, f.val,
                ROW_NUMBER() OVER (PARTITION BY q.id, features.name
                    ORDER BY f.eff DESC, f.known DESC) AS ord
            FROM q CROSS JOIN features LEFT JOIN f
            ON q.region=f.region AND q.n=f.n AND f.name=features.name
                AND f.known<=q.cutoff AND f.eff<=q.cutoff
            ) WHERE ord=1
        """)
        }
    queries = [Query(key=(i,), entity=(r, n), cutoff=at(t)) for i, r, n, t in observations]
    facts = [
        Fact(entity=(r, n), feature=name, effective_at=at(eff), known_at=at(known), value=v)
        for r, n, name, eff, known, v in versions
    ]
    recipe = RECIPE.model_copy(
        update={
            "entity_key": ("string", "integer"),
            "features": names,
            "source_revision": "panel-224",
        }
    )
    result = build_recipe_history(queries, facts, recipe=recipe, source_revision="panel-224")
    assert [row.query for row in result.history.rows] == queries
    actual = {
        (row.query.key[0], name): fact
        for row in result.history.rows
        for name, fact in zip(names, row.matches, strict=True)
    }
    assert actual == expected
    assert len(actual) == 468 and sum(v is None for v in actual.values()) == 282
    assert sum(v is not None and v.value is None for v in actual.values()) == 42
    rows = [
        canonical_digest(
            {
                "query": q.digest(),
                "matches": [
                    f.digest() if (f := expected[q.key[0], name]) is not None else None
                    for name in names
                ],
            }
        )
        for q in queries
    ]
    assert result.selection_digest == canonical_digest(
        {"features": list(names), "rows": [*sorted(rows)]}
    )
    assert result.digest == canonical_digest(
        {
            "recipe": recipe.digest(),
            "input": result.history.digest,
            "selection": result.selection_digest,
        }
    )


def test_observation_key_uses_ordered_recipe_types() -> None:
    recipe = RECIPE.model_copy(update={"observation_key": ("string", "integer")})
    queries = [QUERIES[0].model_copy(update={"key": (text, 42)}) for text in ("001", "1")]
    result = build_recipe_history(queries, FACTS, recipe=recipe, source_revision="usage-v3")
    assert [row.query.key for row in result.history.rows] == [("001", 42), ("1", 42)]
    swapped = queries[0].model_copy(update={"key": (42, "001")})
    with pytest.raises(ValueError, match="key"):
        build_recipe_history([swapped], FACTS, recipe=recipe, source_revision="usage-v3")


def test_recipe_copy_cannot_leave_mutable_keys_in_evidence() -> None:
    invalid = RECIPE.model_copy(update={"entity_key": ["string", "string"]})
    with pytest.raises(ValueError):
        build_recipe_history(QUERIES, FACTS, recipe=invalid, source_revision="usage-v3")
