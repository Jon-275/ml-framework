"""Measure synthetic installed providers before import, then recheck on restart."""

import base64
import sys
from hashlib import sha256
from pathlib import Path

import pytest
from ml_contracts.scheduled_jobs import JOB_RUNNER_GROUP
from ml_framework.estimator_providers import GROUP


@pytest.mark.parametrize(
    "group,name", [(JOB_RUNNER_GROUP, "sla-check"), (GROUP, "regression.local-review")]
)
def test_providers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, group: str, name: str) -> None:
    """One reviewed payload may load only after the complete declarations are reconciled."""
    from ml_delivery.job_providers import inspect_inventory, load_reviewed, reviewed_inventory

    root = tmp_path / "site"
    metadata = root / "synthetic-1.0.dist-info"
    metadata.mkdir(parents=True)
    monkeypatch.setattr(sys, "path", [str(root)])
    marker = tmp_path / "marker"
    name_file = "synthetic_review.py"
    module = root / name_file
    target = b"def reviewed(*args): return 7\n"
    module.write_bytes(target)
    metadata.joinpath("METADATA").write_text("Name: synthetic\nVersion: 1.0\n")
    entry = metadata / "entry_points.txt"
    declaration = f"[{group}]\n{name}=synthetic_review:reviewed\n"
    entry.write_text(declaration)

    def bind(payload: bytes) -> None:
        digest = base64.urlsafe_b64encode(sha256(payload).digest()).decode().rstrip("=")
        (metadata / "RECORD").write_text(f"{name_file},sha256={digest},{len(payload)}\n")

    bind(target)
    approvals = inspect_inventory()
    assert len(approvals) == 1
    single = approvals[0]
    assert (single.owner, single.version, single.name) == ("synthetic", "1.0", name)
    assert reviewed_inventory(approvals) == approvals
    for amendment in (
        "",
        declaration + declaration.splitlines()[1] + "\n",
        declaration.replace("reviewed", "other"),
    ):
        entry.write_text(amendment)
        with pytest.raises(ValueError):
            reviewed_inventory(approvals)
    entry.write_text(declaration)
    changed = f"open({str(marker)!r},'w').close()\n".encode() + target
    module.write_bytes(changed)
    with pytest.raises(ValueError):
        load_reviewed(approvals, single)
    bind(changed)
    with pytest.raises(ValueError):
        load_reviewed(approvals, single)
    assert not marker.exists() and "synthetic_review" not in sys.modules
    module.write_bytes(target)
    bind(target)
    with pytest.raises(ValueError):
        load_reviewed((), single)
    assert "synthetic_review" not in sys.modules
    if group == JOB_RUNNER_GROUP:
        try:
            runner = load_reviewed(approvals, single)
            assert callable(runner)
            assert runner() == 7
        finally:
            sys.modules.pop("synthetic_review", None)
    else:
        from ml_framework import estimator_providers

        requests: list[estimator_providers.Provider] = []
        monkeypatch.setattr(estimator_providers, "register_provider", requests.append)
        load_reviewed(approvals, single)
        assert requests == [single.estimator()]
