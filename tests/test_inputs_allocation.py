"""Source controls are retained independently, including missing measures."""

from datetime import timedelta
from typing import Any

import pytest
from examples.allocation.inputs import Account, Control, Fact, Seller, Territory, freeze
from hypothesis import given
from hypothesis import strategies as st
from tests.test_scope_allocation import END, NOW, scope

A = "9007199254740992"
B = "9007199254740993"
MID = NOW + timedelta(days=2)
TICK = timedelta(microseconds=1)


def metadata(key: str) -> dict[str, Any]:
    return dict(
        source="file",
        source_key=key,
        key=key,
        revision="1",
        observed=NOW,
        available=NOW,
        start=NOW,
        end=END,
    )


def rows() -> tuple[Fact, ...]:
    return (
        Account(
            **metadata(A),
            minutes=30,
            installed=5,
            potential=9,
            geography="west",
            prior_owner="X",
            prior_territory="T",
            baseline="v1",
        ),
        Account(**metadata(B), minutes=None, installed=2, potential=None, parent=A),
        Seller(**metadata("X"), minutes=110, absence=10, ramp_bp=7500, committed=5, eligible=True),
        Territory(**metadata("T"), bucket="west", staff=("X",)),
    )


CONTROL = Control(
    start=NOW,
    end=END,
    accounts=(A, B),
    sellers=("X",),
    territories=("T",),
    installed=7,
    potential=9,
    demand=30,
    capacity=70,
)


@given(st.permutations(rows()))
def test_as_of(facts: list[Fact]) -> None:
    (part,) = freeze(scope(), tuple(facts), (CONTROL,))
    assert part == freeze(scope(), rows(), (CONTROL,))[0]
    assert part.unknowns == ((B, "geography"), (B, "minutes"), (B, "potential"))
    assert part.sellers[0].capacity == 70


@pytest.mark.parametrize(
    "change",
    [
        {"key": int(A)},
        {"key": B},
        {"parent": B},
        {"parent": "missing"},
        {"available": NOW + TICK},
        {"fit_cutoff": NOW + TICK},
        {"minutes": 30.0},
        {"potential": 8},
        {"revision": " "},
        {"prior_owner": "absent"},
    ],
)
def test_bad_fact(change: dict[str, object]) -> None:
    a, *rest = rows()
    with pytest.raises(ValueError):
        freeze(scope(), (a.model_copy(update=change), *rest), (CONTROL,))


def test_staff_transition() -> None:
    a, b, x, t = rows()
    early = x.model_copy(update={"end": MID})
    late = x.model_copy(
        update={"start": MID, "revision": "2", "eligible": False, "scheduled": True}
    )
    parts = (
        CONTROL.model_copy(update={"end": MID}),
        CONTROL.model_copy(update={"start": MID, "capacity": 0}),
    )
    assert len(freeze(scope(), (a, b, early, late, t), parts)) == 2
    for bad in (
        late.model_copy(update={"scheduled": False}),
        late.model_copy(update={"start": MID - TICK}),
        late.model_copy(update={"start": MID + TICK}),
    ):
        with pytest.raises(ValueError):
            freeze(scope(), (a, b, early, bad, t), parts)


def test_frozen_revision_and_natural_keys() -> None:
    a, b, x, t = rows()
    for update in (
        {"source_key": A},
        {"minutes": False},
        {"protected": True},
        {"status": "continuing"},
    ):
        with pytest.raises(ValueError):
            freeze(scope(), (a, b.model_copy(update=update), x, t), (CONTROL,))
    for controls in ((CONTROL, CONTROL), (CONTROL.model_copy(update={"accounts": (A, A)}),)):
        with pytest.raises(ValueError):
            freeze(scope(), rows(), controls)
    with pytest.raises(ValueError):
        freeze(scope(), (*rows(), a.model_copy(update={"revision": "2"})), (CONTROL,))


def test_private_refusal() -> None:
    with pytest.raises(ValueError) as exc:
        freeze(
            scope(),
            (rows()[0].model_copy(update={"key": "private marker"}), *rows()[1:]),
            (CONTROL,),
        )
    assert "private marker" not in str(exc.value)


@pytest.mark.parametrize(
    "mutation",
    [{"prior_owner": None}, {"available": NOW + TICK}, {"start": MID}, {"installed": 18}],
)
def test_reloaded_controls(mutation: dict[str, object]) -> None:
    from examples.allocation.inputs import Slice
    from examples.allocation.rules import evaluate

    first, *rest = rows()
    (part,) = freeze(scope(), (first.model_copy(update={"protected": True}), *rest), (CONTROL,))
    changed = part.model_copy(
        update={"accounts": (part.accounts[0].model_copy(update=mutation), part.accounts[1])}
    )
    with pytest.raises(ValueError):
        Slice.model_validate_json(changed.model_dump_json())
    with pytest.raises(ValueError):
        evaluate(changed)
