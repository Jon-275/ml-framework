"""An exported draft must survive exact readback and independent reconciliation."""

import json
from dataclasses import replace

import pytest
from examples.allocation.joint import search
from examples.allocation.plan import export, readback
from tests.test_joint_allocation import scenario
from tests.test_plan_oracle import load_case, validate


@pytest.mark.parametrize("number", range(1, 17))
def test_readback(number: int) -> None:
    label = f"S{number:02}"
    s = scenario(label)
    result = search(s).joint
    data = export(s, result)
    assert readback(s, data) == result
    saved = json.loads(data)
    assert saved["status"] == ("complete" if result.complete else "partial")
    assert validate(load_case(label), tuple(map(tuple, saved["rows"]))).complete == result.complete
    assert len(saved["reasons"]) == len(s.part.accounts)


def test_missing_row_or_duplicate_service() -> None:
    s = scenario("S11")
    proposed = search(s).joint
    data = export(s, proposed)
    for field in ("units", "rows", "staff", "credits", "reasons", "roles", "membership"):
        body = json.loads(data)
        if field == "roles":
            body[field] *= 2
        else:
            body[field].pop()
        with pytest.raises(ValueError):
            readback(s, json.dumps(body, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ValueError):
        readback(replace(s, max_moves=0), data)
    with pytest.raises(ValueError):
        export(s, replace(proposed, rows=proposed.rows[:1]))
    with pytest.raises(ValueError):
        export(replace(s, roles=s.roles * 2), proposed)


def test_parent_readback_uses_original_facts() -> None:
    from examples.allocation.plan import _audit

    s = scenario("S02")
    result = search(s).joint
    a, b, *rest = s.part.accounts
    changed = s.part.model_copy(
        update={"accounts": (a, b.model_copy(update={"parent": "A"}), *rest)}
    )
    with pytest.raises(ValueError, match="split parent"):
        _audit(replace(s, part=changed), result)


def test_reject_omitted_unit_even_when_bytes_are_reissued() -> None:
    from examples.allocation.plan import _audit

    s = scenario("S02")
    result = search(s).joint
    with pytest.raises(ValueError, match="membership"):
        _audit(replace(s, graph=replace(s.graph, units=s.graph.units[1:])), result)


def test_unordered_edges_and_credits() -> None:
    s = scenario("S02")
    assert s.graph.adjacency
    adjacency = s.graph.adjacency.model_copy(
        update={"edges": tuple((b, a) for a, b in s.graph.edges[::-1])}
    )
    flipped = replace(s, graph=replace(s.graph, adjacency=adjacency))
    saved = export(s, search(s).joint)
    assert readback(flipped, saved) == search(s).joint
    shared = scenario("S11")
    reordered = replace(shared, credits=shared.credits[::-1])
    assert export(shared, search(shared).joint) == export(reordered, search(reordered).joint)


def test_replay_preserves_role_counts_and_rejects_duplicates() -> None:
    s = scenario("S11")
    role = replace(s.roles[0], minutes=15)
    trial = replace(s, roles=(replace(role, site="A"), role))
    other = replace(trial, roles=trial.roles[::-1], credits=trial.credits[::-1])
    data = export(trial, search(trial).joint)
    assert data == export(other, search(other).joint)
    assert readback(other, data).coverage.loads == (("X", 120), ("Y", 30))
    with pytest.raises(ValueError):
        readback(replace(trial, rules=trial.rules * 2), data)
