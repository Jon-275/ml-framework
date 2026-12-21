"""A verified candidate still requires a complete, separately reviewed gate inventory."""

import json
from hashlib import sha256
from pathlib import Path

import pytest


def test_release(tmp_path: Path) -> None:
    """Withhold a recommendation for missing, mismatched or contrary evidence."""
    from scripts.check_workflow_release import REQUIRED, blockers

    revision = "b" * 40
    gates = {}
    for name in REQUIRED:
        digest = sha256(name.encode()).hexdigest()
        (tmp_path / digest).write_text(name)
        gates[name] = dict(
            revision=revision, reviewer="synthetic", result="confirmed", evidence=digest
        )

    def check() -> tuple[str, ...]:
        data = json.dumps(gates).encode()
        return blockers(tmp_path, data, revision=revision, approved=sha256(data).hexdigest())

    assert not check()
    for name in REQUIRED:
        item = gates.pop(name)
        assert check() == (name,)
        gates[name] = item
    for name in ("restore", "audit_spend", "decision_parity", "app", "benchmark"):
        gates[name]["result"] = "held"
    assert set(check()) == {"restore", "audit_spend", "decision_parity", "app", "benchmark"}
    gates["app"]["revision"] = "c" * 40
    assert "app" in check()
    (tmp_path / gates["codex"]["evidence"]).unlink()
    assert "codex" in check()
    with pytest.raises(ValueError):
        blockers(tmp_path, json.dumps(gates).encode(), revision=revision, approved="0" * 64)
