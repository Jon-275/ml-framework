"""Read historical and future profile evidence without using the live dependency solution."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from scripts import check_enhancement as check
from scripts.verify_install import ROOT

if TYPE_CHECKING:
    from scripts.check_generation import ProfileBuild

FIVE = ("ml_contracts", "ml_framework", "ml_delivery", "ml_http", "ml_adapters")
SIX = (*FIVE, "ml_reporting")
DEV = "1.5.0.dev1"
NOTEBOOK = {"notebook": "7", "ipykernel": "6", "nbformat": "5", "nbclient": "1"}
CHANGE: dict[str, tuple[str | None, str | None]] = {
    key: (None, pin) for key, pin in {"pyyaml": "6.0.3", **NOTEBOOK}.items()
}


def _build(
    folder: Path, *, workflow: bool, version: str | None = None, fault: str = ""
) -> ProfileBuild:
    """Create independent inert artifacts, installed metadata and a separate review pin."""
    from scripts.check_generation import ProfileBuild

    version = version or (DEV if workflow else "1.4.0")
    names = SIX if workflow else FIVE
    artifacts: dict[str, str] = {}
    for kind in ("direct", "rebuilt"):
        (folder / kind).mkdir(parents=True)
        for name in names:
            for suffix in (
                ("-py3-none-any.whl", ".tar.gz") if kind == "direct" else ("-py3-none-any.whl",)
            ):
                path = folder / kind / f"{name}-{version}{suffix}"
                path.write_text(path.name)
                artifacts[f"{kind}/{path.name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    external = {
        "pydantic": "2",
        "numpy": "2",
        "statsforecast": "1",
        "mlforecast": "1",
        "requests": "2",
    }
    if workflow:
        external["pyyaml"] = "6.0.3"
        external.update(NOTEBOOK)
    constraints = folder / "constraints.txt"
    constraints.write_text("".join(f"{k}=={v}\n" for k, v in external.items()))
    members = {
        "contracts": ("ml_contracts",),
        "engine": ("ml_contracts", "ml_framework"),
        "tabular": names,
        "forecast": names,
    }
    if workflow:
        members.update(
            {
                "reporting": ("ml_contracts", "ml_reporting"),
                "notebook": names,
                "notebook-forecast": names,
                "tabular-requests": names,
            }
        )
    profiles: dict[str, dict[str, str]] = {}
    for profile, packages in members.items():
        inventory = {pkg.replace("_", "-"): version for pkg in packages}
        inventory["pydantic"] = "2"
        if "ml_framework" in packages or (profile == "reporting" and fault == "training"):
            inventory["numpy"] = "2"
        if "forecast" in profile:
            inventory["statsforecast"] = "1"
            if fault != "missing-forecast":
                inventory["mlforecast"] = "1"
        if "notebook" in profile and fault != "missing-notebook":
            inventory.update(NOTEBOOK)
        if "requests" in profile:
            inventory["requests"] = "2"
        if workflow and "ml_delivery" in packages:
            inventory["pyyaml"] = "6.0.2" if fault == "incompatible" else "6.0.3"
        if profile == "tabular" and fault == "swap":
            inventory["ml-other"] = inventory.pop("ml-http")
        profiles[profile] = inventory
        for kind in ("direct", "rebuilt"):
            site = folder / f"{kind}-{profile}" / "lib/python3.12/site-packages"
            for name, pin in inventory.items():
                path = site / f"{name}-{pin}.dist-info" / "METADATA"
                path.parent.mkdir(parents=True)
                path.write_text(f"Name: {name}\nVersion: {pin}\n")
    manifest = folder.with_suffix(".json")
    record = dict(
        version=version,
        revision=("a" if workflow else "b") * 40,
        lock=("c" if workflow else "d") * 64,
        constraints=check.digest(constraints),
        artifacts=artifacts,
        profiles=profiles,
    )
    manifest.write_text(json.dumps(record))
    return ProfileBuild(folder, version, manifest, check.digest(manifest))


@pytest.mark.parametrize("version", [DEV, "1.5.0", "1.5.1", "1.5.2"])
def test_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    """Separate independent reviewed identities and fail closed on dependency drift."""
    from scripts.check_generation import fingerprint, qualify_profiles

    def unavailable(*args: str) -> str:
        raise AssertionError("A retained build must never consult the current checkout")

    monkeypatch.setattr(check, "export", unavailable)
    old = _build(tmp_path / "old", workflow=False)
    new = _build(tmp_path / "new", workflow=True, version=version)
    before = fingerprint(tmp_path)
    for _ in range(2):
        qualify_profiles(old, new, reviewed_changes=CHANGE)
    with pytest.raises(ValueError, match="dependency changes"):
        qualify_profiles(old, new, reviewed_changes={})
    with pytest.raises(ValueError):
        qualify_profiles(old, new._replace(sha256=old.sha256), reviewed_changes=CHANGE)
    for fault in ("incompatible", "training", "swap", "missing-notebook", "missing-forecast"):
        broken = _build(tmp_path / fault, workflow=True, version=version, fault=fault)
        assert broken.version == version
        with pytest.raises(ValueError):
            qualify_profiles(old, broken, reviewed_changes=CHANGE)
    assert all(check.digest(tmp_path / name) == pin for name, pin in before.items())


def test_receipts() -> None:
    """Keep the published release records byte-for-byte and check five historical wheel pairs."""
    stable = ROOT / "scripts/fixtures/stable-sha256.txt"
    manifest = ROOT / "engineering/distribution.json"
    assert (
        check.digest(stable) == "9b9f1fb15d10bded68f033126c9e09fd6f2d1870fece5459d12614a92312ec9d"
    )
    assert (
        check.digest(manifest) == "e0acf9b9d56798e81a0fc3362bbd1d3292be3193f6a2d54ff134962bde466fdb"
    )
    hashes = json.loads(manifest.read_bytes())["artifacts"]
    assert len(hashes) == 15
    for name in FIVE:
        filename = f"{name}-1.4.0-py3-none-any.whl"
        assert hashes[f"direct/{filename}"] == hashes[f"rebuilt/{filename}"]


@pytest.mark.parametrize("kind", ["direct", "rebuilt"])
def test_changed_files(tmp_path: Path, kind: str) -> None:
    """Neither an extra wheel nor a replacement at equal count may pass verification."""
    from scripts.check_generation import qualify_profiles

    old = _build(tmp_path / "old", workflow=False)
    new = _build(tmp_path / "new", workflow=True)
    extra = old.folder / kind / "ml_reporting-1.4.0-py3-none-any.whl"
    extra.touch()
    with pytest.raises(ValueError, match="package set"):
        qualify_profiles(old, new, reviewed_changes=CHANGE)
    extra.unlink()
    for filename in ["ml_reporting-1.5.0.dev1-py3-none-any.whl", "ml_http-1.5.0.dev1.tar.gz"]:
        path = new.folder / ("direct" if filename.endswith("gz") else kind) / filename
        path.unlink()
        with pytest.raises(ValueError):
            qualify_profiles(old, new, reviewed_changes=CHANGE)
        path.write_text(filename)
    wheel = f"ml_reporting-{DEV}-py3-none-any.whl"
    (new.folder / kind / wheel).write_bytes(b"altered")
    with pytest.raises(ValueError, match="Rebuilt wheel differs"):
        qualify_profiles(old, new, reviewed_changes=CHANGE)
    for directory in ("direct", "rebuilt"):
        (new.folder / directory / wheel).write_bytes(b"altered")
    with pytest.raises(ValueError):
        qualify_profiles(old, new, reviewed_changes=CHANGE)


def test_installed_drift(tmp_path: Path) -> None:
    """Refuse a duplicate distribution and a workspace member absent from the rebuild."""
    from scripts.check_generation import qualify_profiles

    old = _build(tmp_path / "old", workflow=False)
    new = _build(tmp_path / "new", workflow=True)
    meta = next((new.folder / "rebuilt-reporting").rglob("ml-reporting-*/METADATA"))
    extra = meta.parent.parent / "duplicate-1.dist-info" / "METADATA"
    extra.parent.mkdir()
    extra.write_bytes(meta.read_bytes())
    with pytest.raises(ValueError, match="Ambiguous"):
        qualify_profiles(old, new, reviewed_changes=CHANGE)
    extra.unlink()
    meta.unlink()
    with pytest.raises(ValueError):
        qualify_profiles(old, new, reviewed_changes=CHANGE)


def test_no_republished_version(tmp_path: Path) -> None:
    """Never accept workflow under an existing stable identity."""
    from scripts.check_generation import qualify_profiles

    old = _build(tmp_path / "old", workflow=False)
    new = _build(tmp_path / "new", workflow=True, version="1.4.0")
    with pytest.raises(ValueError):
        qualify_profiles(old, new, reviewed_changes=CHANGE)


def test_historical_rehearsal_uses_retained_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify staged generation checks without importing the current lock solution."""
    from scripts import check_generation as driver
    from scripts.qualify_candidate import Release

    old = _build(tmp_path / "old", workflow=False)
    record = check.retained(*old)
    release = driver.verified_release(old.version, record)
    expected: dict[str, str] = json.loads(old.manifest.read_bytes())["profiles"]["tabular"]

    def install(
        root: Path, python: Path, name: str, profile: str, selected: Release
    ) -> dict[str, str]:
        assert profile == "tabular" and selected == release
        return expected.copy()

    monkeypatch.setattr(driver, "install", install)
    driver.software(tmp_path, tmp_path / "python", "previous", release)
    expected["numpy"] = "999"
    with pytest.raises(ValueError, match="inventory differs"):
        driver.software(tmp_path, tmp_path / "python", "previous", release)


def test_reject_linked_metadata(tmp_path: Path) -> None:
    """An external file must not supply the installed distribution identity."""
    from scripts.check_generation import qualify_profiles

    old = _build(tmp_path / "old", workflow=False)
    new = _build(tmp_path / "new", workflow=True)
    meta = next((new.folder / "direct-reporting").rglob("ml-reporting-*/METADATA"))
    meta.symlink_to(meta.rename(tmp_path / "external"))
    with pytest.raises(ValueError):
        qualify_profiles(old, new, reviewed_changes=CHANGE)


def test_legacy_pair_rehearsal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The 1.0.0 control borrows only external versions from the verified paired release."""
    from scripts import check_generation as driver
    from scripts import check_stable as stable
    from scripts.qualify_candidate import Release

    old = _build(tmp_path / "old", workflow=False, version="1.0.0")
    new = _build(tmp_path / "new", workflow=False, version="1.1.0")
    constraints = old.folder / "constraints.txt"
    # Substitute only the immutable fixture pins. Exercise verification and staging on disk.
    legacy = json.loads(old.manifest.read_bytes())
    pins = {key: pin for key, pin in legacy["artifacts"].items() if key.startswith("direct/")}
    pins["constraints.txt"] = legacy["constraints"]
    monkeypatch.setattr(stable, "read_pins", lambda: pins)
    assert stable.verify(old.folder).tabular is None
    observed: list[tuple[str, str]] = []
    external = {"pydantic": "2", "numpy": "2"}

    def install(
        root: Path, python: Path, name: str, profile: str, release: Release
    ) -> dict[str, str]:
        """Read the staged filenames as the installed workspace versions."""
        assert profile == "tabular"
        observed.append((name, release.version))
        local = {
            path.name.split("-")[0]: path.name.split("-")[1]
            for path in (root.parent / name).glob("*.whl")
        }
        assert local == dict.fromkeys(FIVE, release.version)
        return {**local, **external}

    def probe(root: Path, *args: str | Path) -> None:
        """Use an inert backup in place of the installed generation subprocess."""
        if args[-3] == "create":
            (root / "backup").mkdir()
            (root / "backup" / "saved").write_bytes(b"original")

    def rehearse() -> None:
        driver.rehearse(
            old.folder,
            new.folder,
            new.manifest,
            new.sha256,
            previous_version=old.version,
            candidate_version=new.version,
        )

    monkeypatch.setattr(driver, "install", install)
    monkeypatch.setattr(driver, "run", probe)
    rehearse()
    assert observed == [("previous", "1.0.0"), ("candidate", "1.1.0"), ("previous", "1.0.0")]
    observed.clear()
    external["numpy"] = "999"
    with pytest.raises(ValueError, match="Dependency inventory differs"):
        rehearse()
    assert observed == [("previous", "1.0.0")]
    observed.clear()
    external["numpy"] = "2"
    constraints.write_text(constraints.read_text().replace("numpy==2", "numpy==3"))
    pins["constraints.txt"] = check.digest(constraints)
    with pytest.raises(ValueError, match="identical external constraints"):
        rehearse()
    assert not observed


@pytest.mark.parametrize("kind", ["direct", "rebuilt"])
@pytest.mark.timeout(3)
def test_fifo_metadata(tmp_path: Path, kind: str) -> None:
    """A named pipe must fail before metadata reading. The restored inventory still passes."""
    import os

    from scripts.check_generation import qualify_profiles

    old = _build(tmp_path / "old", workflow=False)
    new = _build(tmp_path / "new", workflow=True)
    meta = next((new.folder / f"{kind}-reporting").rglob("ml-reporting-*/METADATA"))
    raw = meta.read_bytes()
    meta.unlink()
    os.mkfifo(meta)
    with pytest.raises(ValueError, match="regular"):
        qualify_profiles(old, new, reviewed_changes=CHANGE)
    meta.unlink()
    meta.write_bytes(raw)
    qualify_profiles(old, new, reviewed_changes=CHANGE)


@pytest.mark.parametrize(
    "location", ["example.egg-info", "example.dist-info", "example.egg-info/PKG-INFO"]
)
@pytest.mark.timeout(3)
def test_metadata_fallback_cannot_block(tmp_path: Path, location: str) -> None:
    """Reject unsupported special files even at legacy fallback locations."""
    import os

    path = tmp_path / location
    path.parent.mkdir(exist_ok=True)
    os.mkfifo(path)
    with pytest.raises(ValueError, match="regular"):
        check.installed(tmp_path)


def test_regular_legacy_metadata(tmp_path: Path) -> None:
    """Keep both historical egg-info layouts and require a real metadata payload."""
    path = tmp_path / "example.egg-info"
    raw = b"Name: example\nVersion: 1\n"
    path.write_bytes(raw)
    assert check.installed(tmp_path) == {"example": "1"}
    path.unlink()
    path.mkdir()
    (path / "PKG-INFO").write_bytes(raw)
    assert check.installed(tmp_path) == {"example": "1"}
    (path / "PKG-INFO").unlink()
    with pytest.raises(ValueError, match="regular"):
        check.installed(tmp_path)
