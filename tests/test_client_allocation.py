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
    s = sample()
    data = pack(s, "swap", 0)
    checked = read(s, data, "swap", 0)
    assert checked.diff.moves == ("B", "D")
    assert checked.diff.moved_potential == 8
    assert sorted(m.potential for m in checked.balances.sellers.rows) == [10, 10]
    assert len(checked.reasons) == 4
    assert pack(replace(s, rules=s.rules[::-1]), "swap", 0) == data
    path = tmp_path / "client"
    result = rehearse(path, s, data, "swap")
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
