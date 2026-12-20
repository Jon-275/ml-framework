"""Hard locks, exceptions and preference are separate dated decisions."""

import pytest
from examples.allocation.baseline import compare
from examples.allocation.inputs import Seller, freeze
from examples.allocation.rules import ExceptionGrant, Rule, evaluate
from tests.test_inputs_allocation import CONTROL, MID, TICK, A, B, metadata, rows
from tests.test_scope_allocation import END, NOW, scope

NAMED = Rule(
    key="named",
    owner="enterprise",
    revision="1",
    layer="primary",
    start=NOW,
    end=END,
    available=NOW,
    accounts=(A,),
    allowed=("Y",),
    authority="vp",
    hard=True,
    priority=1,
)
GROUP = Rule.model_validate(
    NAMED.model_dump() | {"key": "group", "accounts": (A, B), "owner": "local", "allowed": ("X",)}
)
GRANT = ExceptionGrant(
    decision="plan1",
    start=NOW,
    end=END,
    available=NOW,
    rule="named",
    revision="1",
    account=A,
    approved_by="vp",
    rationale="transfer delay",
)


def test_s08_conflict() -> None:
    a, b, x, t = rows()
    y = Seller(**metadata("Y"), minutes=100, eligible=True)
    part = freeze(
        scope(),
        (a, b, x, y, t.model_copy(update={"staff": ("X", "Y")})),
        (CONTROL.model_copy(update={"sellers": ("X", "Y"), "capacity": 170}),),
    )[0]
    rules = (NAMED, GROUP)
    result = evaluate(part, rules)
    assert result[A].conflict == (("group", "local"), ("named", "enterprise"))
    assert result[B].allowed == ("X",)
    assert compare(part, rules)[1].rows[0][2] is None
    excluded = part.model_copy(update={"scope": scope().model_copy(update={"excluded": (A,)})})
    assert evaluate(excluded, rules)[A].conflict == result[A].conflict
    soft = GROUP.model_copy(update={"hard": False})
    assert compare(part, (soft,))[1].rows[0][2] == "X"
    assert compare(part, rules, (GRANT,))[1].rows[0][2] == "X"
    assert compare(part, rules)[1] != compare(part, rules, (GRANT,))[1]
    for update in (
        {"approved_by": "other"},
        {"revision": "2"},
        {"end": MID},
        {"available": NOW + TICK},
    ):
        with pytest.raises(ValueError):
            evaluate(part, rules, (GRANT.model_copy(update=update),))
    with pytest.raises(ValueError):
        evaluate(part, (NAMED.model_copy(update={"start": MID}),))


def test_exception_cannot_move_to_another_proposal() -> None:
    a, b, x, t = rows()
    y = Seller(**metadata("Y"), minutes=100, eligible=True)
    part = freeze(
        scope(),
        (a, b, x, y, t),
        (CONTROL.model_copy(update={"sellers": ("X", "Y"), "capacity": 170}),),
    )[0]
    with pytest.raises(ValueError):
        evaluate(part, (NAMED,), (GRANT.model_copy(update={"decision": "plan2"}),))
