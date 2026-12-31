"""Keep checkout installs distinct from the historical signed distribution."""

from pathlib import Path

import pytest
from scripts import verify_install as installer


def test_install(tmp_path: Path) -> None:
    """Preserve the six-package boundary even if an extra project or source appears."""
    from scripts.verify_install import profiles

    packages = set(installer.WORKFLOW_PACKAGES)
    actual = profiles(installer.ROOT / "packages")
    assert len(packages) == 6 and len(actual) == 8
    assert set(actual["reporting"]) == {"ml_contracts", "ml_reporting"}
    assert set(actual["notebook-forecast"]) == packages
    assert "ml_reporting" not in installer.PACKAGES
    with pytest.raises(ValueError):
        profiles(tmp_path)
    for name in packages:
        (tmp_path / name).mkdir()
        (tmp_path / name / "pyproject.toml").write_bytes(
            (installer.ROOT / "packages" / name / "pyproject.toml").read_bytes()
        )
    assert profiles(tmp_path) == actual
    alien = tmp_path / "additional"
    alien.mkdir()
    (alien / "pyproject.toml").write_text('[project]\nname="additional"\n')
    with pytest.raises(ValueError):
        profiles(tmp_path)


@pytest.mark.parametrize("version", ["1.4.0", "1.5.0.dev1", "1.5.0", "1.5.1", "1.5.2"])
def test_upgrade_probe(tmp_path: Path, version: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the upgrade probe a complete command for either installed generation."""
    import json
    from hashlib import sha256
    from subprocess import CompletedProcess

    from scripts import check_workflow_upgrade as upgrade
    from scripts.check_generation import ProfileBuild
    from scripts.qualify_candidate import wheel

    packages = installer.PACKAGES if version == "1.4.0" else installer.WORKFLOW_PACKAGES
    source = tmp_path / "direct"
    source.mkdir()
    artifacts = {}
    for name in packages:
        file = wheel(name, version)
        (source / file).write_bytes(b"fixture")
        artifacts[f"direct/{file}"] = sha256(b"fixture").hexdigest()
    record = tmp_path / "manifest.json"
    record.write_text(json.dumps(dict(artifacts=artifacts, profiles=dict(tabular={}))))
    trial = ProfileBuild(tmp_path, version, record, sha256(record.read_bytes()).hexdigest())
    calls = []

    def inspect(root: Path, *args: str | Path) -> CompletedProcess[str]:
        if "-c" in args:
            calls.append(args)
        return CompletedProcess(args, 0, '{"inventory":{}}')

    monkeypatch.setattr(upgrade, "run", inspect)
    upgrade._software(tmp_path, "test", trial, "direct")
    (probe,) = calls
    compile(str(probe[3]), "<installed>", "exec")
    assert json.loads(str(probe[4])) == dict.fromkeys(packages, version)
    if version == "1.4.0":
        assert "from ml_delivery import Workflow" not in str(probe[3])
    else:
        assert (
            Path(probe[5]).read_bytes()
            == (Path(__file__).parent / "fixtures/workflow/forecast.yaml").read_bytes()
        )


@pytest.mark.parametrize("version", ["1.4.0", "1.5.1", "1.5.2"])
def test_inventory_replay(version: str) -> None:
    """Only pinned historical releases may reproduce the older dependency set."""
    import json
    import resource
    import sys
    import time
    from types import SimpleNamespace

    expected = dict.fromkeys(installer.HISTORICAL_PACKAGES, version)
    probe = str(installer.profile_probe(expected)[0])
    md = SimpleNamespace(distributions=lambda: [SimpleNamespace(name="pillow", version="13.0.0")])
    scope = dict(
        md=md,
        expected=expected,
        json=json,
        resource=resource,
        sys=sys,
        time=time,
        start=time.perf_counter(),
    )
    fragment = probe[probe.index("inventory = {d.name") :]
    if version == "1.5.2":
        with pytest.raises(AssertionError):
            exec(fragment, scope)
    else:
        exec(fragment, scope)
        assert scope["inventory"] == {"pillow": "13.0.0"}
