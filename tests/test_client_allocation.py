"""Check private table completeness independently of the sender's ordering."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from examples.allocation.client import pack, read, rehearse, sample
from examples.allocation.proposal import Receiver
from tests.test_joint_allocation import scenario


@pytest.mark.parametrize(
    "field", ["schema", "proposal", "tables", "reasons", "exceptions", "digest", "balances"]
)
def test_reject_changed_or_missing_table(field: str) -> None:
    s = sample()
    data = pack(s, "swap", 0)
    obj = json.loads(data)
    if field in ("schema", "proposal", "digest"):
        obj["manifest"][field] = "unsupported"
    elif field == "tables":
        obj.pop("tables")
    else:
        obj["tables"].pop(field)
    with pytest.raises(ValueError):
        read(s, json.dumps(obj, sort_keys=True, separators=(",", ":")).encode(), "swap", 0)


def test_reconcile_swap_and_reversal(tmp_path: Path) -> None:
    s = scenario("S04")
    assert len(s.rules) == 4
    data = pack(s, "swap", 0)
    checked = read(s, data, "swap", 0)
    assert checked.diff.moves == ("B", "D")
    assert checked.diff.moved_potential == 8
    assert sorted(m.potential for m in checked.balances.sellers.rows) == [10, 10]
    assert len(checked.reasons) == 4
    other = replace(s, rules=s.rules[::-1])
    assert pack(other, "swap", 0) == data
    assert read(other, data, "swap", 0).draft == checked.draft
    path = tmp_path / "client"
    result = rehearse(path, other, data, "swap")
    assert result.restored and result.generations == (1, 2)
    assert len(Receiver(path).history()) == 2


def test_stale_and_partial() -> None:
    s = sample()
    data = pack(s, "swap", 0)
    with pytest.raises(ValueError):
        read(s, data, "swap", 1)
    with pytest.raises(ValueError):
        read(replace(s, max_moves=0), data, "swap", 0)
    with pytest.raises(ValueError):
        pack(scenario("S03"), "incomplete", 0)


def test_existing_or_unverified_receiver_stays_untouched(tmp_path: Path) -> None:
    s = sample()
    path = tmp_path / "old"
    path.mkdir()
    checkpoint = path / "simulation.sqlite"
    checkpoint.write_bytes(b"preserved")
    with pytest.raises(ValueError, match="fresh"):
        rehearse(path, s, pack(s, "swap", 0), "swap")
    assert checkpoint.read_bytes() == b"preserved"
    changed = scenario("S02")
    with pytest.raises(ValueError, match="prior"):
        rehearse(tmp_path / "new", changed, pack(changed, "swap", 0), "swap")
    assert not (tmp_path / "new").exists()


def test_reissued_digest_does_not_replace_receiver_input() -> None:
    from examples.allocation.client import _hash
    from examples.allocation.plan import _serialize

    s = sample()
    body = json.loads(pack(s, "swap", 0))
    altered = body["tables"]["balances"]["sellers"]["rows"][0]
    altered["potential"] += 1
    manifest = body["manifest"]
    manifest["tables"]["balances"] = _hash(body["tables"]["balances"])
    del manifest["digest"]
    manifest["digest"] = _hash(manifest)
    with pytest.raises(ValueError):
        read(s, _serialize(body), "swap", 0)


def test_material_policy_change_still_rejected() -> None:
    s = scenario("S04")
    changed = replace(s, rules=(s.rules[0].model_copy(update={"revision": "2"}), *s.rules[1:]))
    assert pack(changed, "swap", 0) != pack(s, "swap", 0)
    with pytest.raises(ValueError):
        read(changed, pack(s, "swap", 0), "swap", 0)


def test_unordered_policy_tables_and_ordered_labels() -> None:
    from examples.allocation.rules import ExceptionGrant
    from tests.test_scope_allocation import END, NOW

    s = scenario("S04")
    rule = s.rules[1].model_copy(update={"accounts": ("B", "C"), "authority": "lead"})
    grants = tuple(
        ExceptionGrant(
            start=NOW,
            end=END,
            available=NOW,
            decision=s.part.scope.decision,
            account=k,
            rule=rule.key,
            revision=rule.revision,
            approved_by="lead",
            rationale="test",
        )
        for k in ("B", "C")
    )
    sample = replace(
        s, counts=(1, 2), rules=(s.rules[0], rule), grants=grants, territories=("T0", "T1")
    )
    other = replace(
        sample,
        counts=(2, 1),
        rules=(
            rule.model_copy(update={"accounts": ("C", "B"), "allowed": rule.allowed[::-1]}),
            s.rules[0],
        ),
        grants=grants[::-1],
    )
    data = pack(sample, "swap", 0)
    assert data == pack(other, "swap", 0)
    with pytest.raises(ValueError):
        read(replace(sample, territories=("T1", "T0")), data, "swap", 0)


def test_roster_and_travel_table_order_preserve_binding() -> None:
    from examples.allocation.balance import Travel
    from examples.allocation.units import build_units
    from tests.test_scope_allocation import END, NOW

    s = scenario("S04")
    c = s.part.control
    travel = Travel(
        source="demo",
        revision="1",
        available=NOW,
        start=NOW,
        end=END,
        entries=tuple((k, x, 1) for k in c.accounts for x in c.sellers),
    )
    s = replace(s, travel=travel)
    p = s.part.model_copy(
        update={
            "control": c.model_copy(
                update={
                    "accounts": c.accounts[::-1],
                    "sellers": c.sellers[::-1],
                    "territories": c.territories[::-1],
                }
            )
        }
    )
    t = replace(
        s,
        part=p,
        graph=build_units(p),
        travel=travel.model_copy(update={"entries": travel.entries[::-1]}),
    )
    assert pack(t, "swap", 0) == pack(s, "swap", 0)
    with pytest.raises(ValueError, match="stale graph"):
        pack(replace(s, part=p), "swap", 0)
