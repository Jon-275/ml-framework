"""Structural evidence checks use artificial placeholders and never qualify a host."""

import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
from ml_delivery.skill_distribution import PIN, VERSION

NAMES = (
    "ml-design",
    "ml-check-data",
    "ml-run",
    "ml-score",
    "ml-analyze",
    "ml-compare",
    "ml-report",
    "ml-monitor",
    "ml-verify",
)


def rehearsal(folder: Path, host: str, model: str) -> dict[str, Any]:
    """Generate private dummy digests solely to exercise fail-closed structural checks."""
    from scripts.check_workflow_traces import LIFECYCLE

    def artifact(label: str) -> str:
        data = label.encode()
        digest = sha256(data).hexdigest()
        (folder / digest).write_bytes(data)
        return digest

    checks = {name: artifact(name) for name in LIFECYCLE}
    if host == "agy":
        checks["chat_notebook_job_handoff"] = artifact("handoff")
    cases = []
    for name in NAMES:
        for kind in ("success", "failure", "non_trigger"):
            cases.append(
                dict(
                    skill=name,
                    scenario=kind,
                    manual=artifact(name + kind + "manual"),
                    natural=artifact(name + kind + "natural"),
                    effects_match=True,
                    calls_match=True,
                    values_match=True,
                    limitations_match=True,
                    ids_match=True,
                    writes=kind == "success"
                    and name not in {"ml-verify", "ml-check-data", "ml-analyze"},
                    activated=kind != "non_trigger",
                )
            )
    return dict(
        host=host,
        version="0.0.1",
        model=model,
        reviewer="Fixture",
        operator="Example",
        skill_version=VERSION,
        skill_digest=PIN,
        revision="b" * 40,
        checks=checks,
        cases=cases,
    )


def validate(doc: dict[str, Any], folder: Path, host: str) -> None:
    """Match independently supplied manifest and source pins."""
    from scripts import check_workflow_hosts as audit

    raw = json.dumps(doc).encode()
    getattr(audit, host)(folder, raw, approved=sha256(raw).hexdigest(), revision="b" * 40)


def test_codex(tmp_path: Path) -> None:
    """Reject missing activation cases, identity drift, duplicate files and unrelated calls."""
    doc = rehearsal(tmp_path, "codex", "model-1")
    validate(doc, tmp_path, "codex")
    delta: dict[str, object]
    for delta in (
        dict(version="unverified"),
        dict(cases=doc["cases"][:-1]),
        dict(reviewer="Example"),
        dict(skill_digest="c" * 64),
        dict(checks={}),
        dict(host="claude"),
    ):
        with pytest.raises(ValueError):
            validate(doc | delta, tmp_path, "codex")
    doc["cases"][2]["activated"] = True
    with pytest.raises(ValueError):
        validate(doc, tmp_path, "codex")
    doc["cases"][2]["activated"] = False
    (tmp_path / doc["cases"][0]["manual"]).write_text("changed")
    with pytest.raises(ValueError):
        validate(doc, tmp_path, "codex")
