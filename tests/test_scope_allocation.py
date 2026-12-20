"""A locked map and an empty book cannot silently become rebuilds."""

from datetime import UTC, datetime, timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st

from examples.allocation.scope import Scope

NOW = datetime(2026, 1, 1, tzinfo=UTC)
END = NOW + timedelta(days=7)


def scope() -> Scope:
    return Scope(
        decision="plan1",
        planner="ops",
        market="west",
        cutoff=NOW,
        start=NOW,
        end=END,
        baseline="v1",
        mode="review",
    )


@given(st.sampled_from(["layout", "membership"]))
def test_fixed_map(layer: str) -> None:
    fixed = Scope.model_validate(scope().model_dump() | {"mode": "fixed"})
    assert fixed.layers == ("staff", "primary")
    with pytest.raises(ValueError, match="locked"):
        fixed.authorize(layer)


def test_new_and_direct() -> None:
    data = scope().model_dump()
    new = Scope.model_validate(data | {"mode": "new", "baseline": None})
    assert new.layers == scope().layers and new.baseline is None
    direct = Scope.model_validate(data | {"mode": "direct", "pool": ("X",)})
    assert direct.layers == ("primary",)
    for invalid in (
        {"mode": "new"},
        {"mode": "direct"},
        {"pool": ("X",)},
        {"baseline": None},
        {"end": NOW},
        {"cutoff": END},
        {"start": NOW.replace(tzinfo=None)},
        {"market": 1},
    ):
        with pytest.raises(ValueError):
            Scope.model_validate(data | invalid)
