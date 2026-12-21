"""Check the proposed release unit independently of historical candidate receipts."""

import hashlib
import importlib.metadata as md
import tomllib
from pathlib import Path
from unittest.mock import patch

import pytest
from packaging.requirements import Requirement

ROOT = Path(__file__).parents[1]
DEPS = {
    "ml-contracts": [],
    "ml-http": [],
    "ml-framework": ["ml-contracts"],
    "ml-adapters": ["ml-contracts", "ml-framework", 'ml-http; extra == "requests"'],
    "ml-delivery": [
        "ml-contracts",
        "ml-framework[tabular]",
        "ml-adapters[tabular]",
        "ml-http",
        'ml-framework[forecast]; extra == "forecast"',
    ],
}


def test_release_graph() -> None:
    """An optional extra must not select a different internal generation."""
    assert tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"] == "1.4.0"
    lock = tomllib.loads((ROOT / "uv.lock").read_text())["package"]
    assert {p["name"]: p["version"] for p in lock if p["name"] in DEPS} == dict.fromkeys(
        DEPS, "1.4.0"
    )
    for package, expected in DEPS.items():
        assert md.version(package) == "1.4.0"
        deps = [Requirement(line) for line in md.requires(package) or ()]
        internal = [d for d in deps if d.name.startswith("ml-")]
        assert len(internal) == len(expected)
        assert set(internal) == {
            Requirement(line.replace(";", "==1.4.0;") if ";" in line else line + "==1.4.0")
            for line in expected
        }
        for dep in internal:
            for other in (
                "0.1.1",
                "0.2.0.dev0",
                "1.0.0rc1",
                "1.0.0",
                "1.0.1",
                "1.1.0",
                "1.1.1",
                "1.2.0",
                "1.3.0",
                "1.4.0rc1",
                "1.1.2",
            ):
                assert not dep.specifier.contains(other, prereleases=True)


def test_pinned_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A different release, archive, link or extra file must invalidate the check."""
    from scripts import check_stable as stable

    (tmp_path / "direct").mkdir()
    (tmp_path / "rebuilt").mkdir()
    pins = stable.read_pins()
    assert len(pins) == 11
    expected = {}
    for file in pins:
        body = file.encode()
        (tmp_path / file).write_bytes(body)
        expected[file] = hashlib.sha256(body).hexdigest()
        if file.endswith(".whl"):
            (tmp_path / "rebuilt" / Path(file).name).write_bytes(body)
    monkeypatch.setattr(stable, "read_pins", lambda: expected)
    release = stable.verify(tmp_path)
    assert release.version == "1.0.0" and len(release.pins) == 5
    for folder in ("direct", "rebuilt"):
        extra = tmp_path / folder / "unexpected.whl"
        extra.write_bytes(b"")
        with pytest.raises(ValueError):
            stable.verify(tmp_path)
        extra.unlink()
    for artifact in [p for p in tmp_path.rglob("*") if p.is_file()]:
        contents = artifact.read_bytes()
        artifact.unlink()
        with pytest.raises(ValueError):
            stable.verify(tmp_path)
        artifact.write_bytes(b"changed")
        with pytest.raises(ValueError):
            stable.verify(tmp_path)
        artifact.unlink()
        artifact.symlink_to(tmp_path / "direct")
        with pytest.raises(ValueError):
            stable.verify(tmp_path)
        artifact.unlink()
        artifact.write_bytes(contents)


@pytest.mark.parametrize("fault", ["duplicate", "traversal", "omitted", "wrong-version", "bad-sha"])
def test_invalid_manifest(fault: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Do not use manifest paths to read unrelated files or accept a partial set."""
    from scripts import check_stable as stable

    manifest = tmp_path / "pins"
    lines = stable.MANIFEST.read_text().splitlines()
    if fault == "duplicate":
        lines.append(lines[0])
    elif fault == "traversal":
        lines[0] = lines[0].replace("constraints.txt", "../constraints.txt")
    elif fault == "omitted":
        lines.pop()
    elif fault == "wrong-version":
        lines[1] = lines[1].replace("1.0.0", "0.2.0.dev0")
    elif fault == "bad-sha":
        lines[1] = "z" + lines[1][1:]
    manifest.write_text("\n".join(lines))
    monkeypatch.setattr(stable, "MANIFEST", manifest)
    with pytest.raises(ValueError):
        stable.read_pins()


def test_reject_before_installation(tmp_path: Path) -> None:
    """A failed cross-check must leave no installation or passing summary."""
    from scripts import check_stable as stable

    with patch.object(stable, "qualify") as command:
        with pytest.raises(ValueError):
            stable.rehearse(tmp_path, tmp_path)
        command.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_rehearsal_uses_only_selected_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Propagate the new identity through all upgrades without moving the historical pins."""
    from scripts import check_stable as stable
    from scripts import qualify_candidate as q

    monkeypatch.setattr(q, "ROOT", tmp_path)
    selected = q.Release(stable.VERSION, {pkg: "a" * 64 for pkg in q.CANDIDATE})
    seen = []

    def install(
        root: Path, python: Path, build: str, profile: str, release: q.Release = q.DEVELOPMENT
    ) -> dict[str, str]:
        """Record the release chosen for each temporary installation."""
        if build == "prior":
            return {"pkg": q.OLD}
        assert release == selected
        seen.append((build, profile, python.parents[1].name))
        return {"pkg": release.version}

    def audit(folder: Path, python: Path, *args: str) -> None:
        """Supply an empty backup while checking installer selection."""
        if args[-1] == "create":
            (folder / "backup").mkdir()

    with (
        patch.object(stable, "verify", return_value=selected),
        patch.object(q, "prepare") as stage,
        patch.object(q, "install", side_effect=install),
        patch.object(q, "walks", return_value="1.1.2"),
        patch.object(q, "run", side_effect=audit),
        patch.object(q, "trials", return_value=["mock"]),
    ):
        output = stable.rehearse(tmp_path, tmp_path)
        assert output.name == "complete" and stage.call_args.args[-1] == selected
    assert seen == [
        (build, profile, mode)
        for build in ("direct", "rebuilt")
        for profile in q.PROFILES
        for mode in ("clean", "upgrade")
    ]
    assert q.DEVELOPMENT.version == "0.2.0.dev0"


def test_stable_command_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """No private filenames or partial success text on invalid input."""
    import sys

    from scripts import check_stable as stable

    monkeypatch.setattr(sys, "argv", ["check_stable", str(tmp_path / "SECRET")])
    with pytest.raises(SystemExit) as failure:
        stable.main()
    result = capsys.readouterr()
    assert failure.value.code == 1
    assert not result.out and "Verification stopped" in result.err and "SECRET" not in result.err


@pytest.mark.parametrize(
    ("build", "version"), [("prior", "0.1.1"), ("direct", "0.2.0.dev0"), ("rebuilt", "1.0.0")]
)
def test_forecast_install_generation(tmp_path: Path, build: str, version: str) -> None:
    """Check exact wheels, expected runtime and deprecation checks at the process boundary."""
    import json
    import subprocess

    from scripts import qualify_candidate as q
    from scripts.verify_install import PACKAGES

    release = q.DEVELOPMENT if build == "direct" else q.Release("1.0.0", {})
    result = subprocess.CompletedProcess([], 0, '{"inventory":{}}')
    with patch.object(q, "run", return_value=result) as run:
        q.install(tmp_path, tmp_path / "env/bin/python", build, "forecast", release)
    calls = run.call_args_list
    assert calls[1].args[-5:] == tuple(
        str(tmp_path.parent / build / f"{pkg}-{version}-py3-none-any.whl")
        + ("[forecast]" if pkg == "ml_delivery" else "")
        for pkg in PACKAGES
    )
    probe, expected = calls[-1].args[-2:]
    assert json.loads(expected) == dict.fromkeys(PACKAGES, version)
    assert (q.WARNINGS in probe) == (build != "prior")
    assert "import statsforecast, mlforecast" in probe


def test_local_support_decision() -> None:
    """Keep stable acceptance evidence separate from publishing a release."""
    import csv

    docs = ROOT / "engineering/roadmap"
    with (docs / "tasks.csv").open() as source:
        task = next(t for t in csv.DictReader(source) if t["id"] == "M28d")
    assert task["status"] == "Done" and not task["hold"]
    assert task["evidence"] == "review@docs/roadmap/stable.md"
    with (docs / "releases.csv").open() as source:
        release = next(r for r in csv.DictReader(source) if r["version"] == "1.0.0")
    assert "waiver" in release["gate"]
    assert "stable.md" in (docs / "README.md").read_text()
    record = (docs / "stable.md").read_text()
    assert "ef80989fa6c68e02eb1071ba31c87224e9641c9a" in record
    assert "Jon Malone" in record and "best-effort" in record
