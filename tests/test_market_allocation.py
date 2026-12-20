"""Offline controls without redistributing source data."""

from pathlib import Path

import pytest
from examples.allocation.market import from_pin, synthetic
from hypothesis import given
from hypothesis import strategies as st

PAIRS = (
    ("opp1", "private_marker"),
    ("opp2", None),
    ("opp3", "private_marker"),
    ("opp4", None),
    ("opp5", "other"),
)


@given(st.permutations(PAIRS))
def test_unknowns_are_not_one_customer(pairs: list[tuple[str, str | None]]) -> None:
    sample = synthetic(tuple(pairs), seed=4, sellers=2)
    assert sample == synthetic(PAIRS, seed=4, sellers=2)
    assert sample.source == "synthetic"
    assert sorted(len(ids) for _, ids in sample.groups) == [1, 2]
    assert len(sample.part.accounts) == 2 and len(set(sample.missing)) == 2
    assert len({k for _, ids in sample.groups for k in ids} | set(sample.missing)) == 5
    assert "private_marker" not in repr(sample)
    assert sample.part.digest() != synthetic(PAIRS, seed=5, sellers=2).part.digest()


def test_missing_or_altered_pin(tmp_path: Path) -> None:
    path = tmp_path / "pipeline.zip"
    with pytest.raises(ValueError):
        from_pin(path)
    path.write_bytes(b"incorrect")
    with pytest.raises(ValueError):
        from_pin(path)
    with pytest.raises(ValueError):
        synthetic((*PAIRS, PAIRS[0]))


def test_no_demand_or_outcome_claims() -> None:
    item = synthetic(PAIRS, sellers=2)
    assert {a.key: a.minutes for a in item.part.accounts} == {
        k: 15 * len(keys) for k, keys in item.groups
    }
    assert all(a.method == "synthetic" and a.stage is None for a in item.part.accounts)
    with pytest.raises(ValueError):
        synthetic((("id", None),))
    with pytest.raises(ValueError):
        synthetic((("id", " "),))
