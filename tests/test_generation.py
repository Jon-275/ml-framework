"""Guard the stopped backup and qualify the installed upgrade before execution."""

import json
import sqlite3
import tomllib
from contextlib import closing
from pathlib import Path

import pytest
from ml_delivery import __version__
from scripts import (
    check_enhancement as check,
)
from scripts import (
    check_generation as driver,
)
from scripts import (
    generation_probe as probe,
)
from scripts.check_generation import copy_stopped, fingerprint
from scripts.qualify_candidate import Release, wheel
from scripts.verify_install import PACKAGES, ROOT


def test_changed_generation(tmp_path: Path) -> None:
    """Refuse a lost result, changed content, extra file or linked evidence."""
    saved = tmp_path / "prior"
    saved.mkdir()
    item = saved / "run"
    item.write_bytes(b"sealed")
    old = fingerprint(saved)
    fresh = tmp_path / "restore"
    copy_stopped(saved, fresh, old)
    assert fingerprint(fresh) == old
    item.write_bytes(b"edited")
    with pytest.raises(ValueError):
        copy_stopped(saved, tmp_path / "changed", old)
    item.unlink()
    with pytest.raises(ValueError):
        copy_stopped(saved, tmp_path / "lost", old)
    item.write_bytes(b"sealed")
    extra = saved / "extra"
    extra.touch()
    with pytest.raises(ValueError):
        copy_stopped(saved, tmp_path / "extra", old)
    extra.unlink()
    item.unlink()
    item.symlink_to(fresh / "run")
    with pytest.raises(ValueError):
        fingerprint(saved)
    with pytest.raises(FileExistsError):
        copy_stopped(fresh, fresh, old)


@pytest.mark.parametrize("fault", ["missing", "changed"])
def test_prior_inventory_survives_reopen(tmp_path: Path, fault: str) -> None:
    """A completed, inventoried attempt cannot become legacy on a later read."""
    from ml_adapters.control import saved_inventory
    from ml_adapters.run_inventory import capture_inventory
    from ml_delivery.demo import demo_model, demo_policy, synthetic_dataset
    from ml_delivery.public_data import freeze_public
    from ml_delivery.runner import run_experiment

    spec, frame = synthetic_dataset(300)
    snap = freeze_public(tmp_path, spec, frame, {}, probe.DUE)["csv_snapshot"]
    result = run_experiment(tmp_path, demo_model(spec), demo_policy(10), snap, "prior")
    receipt = probe.pin(tmp_path, result)
    db = tmp_path / "control.sqlite"
    original = saved_inventory(db, receipt.run_id, receipt.attempt)
    assert original and original.inventory == capture_inventory()
    expected = original.digest()
    for _ in range(2):
        probe.verify_inventory(tmp_path, receipt, __version__, expected)
    with pytest.raises(ValueError):
        probe.verify_inventory(tmp_path, receipt, "1.0.0", None)
    with closing(sqlite3.connect(db)) as conn, conn:
        if fault == "missing":
            conn.execute("DELETE FROM run_inventories")
        else:
            other = original.model_copy(update={"binding": "a" * 64})
            conn.execute(
                "UPDATE run_inventories SET payload=?, digest=?",
                (other.model_dump_json(), other.digest()),
            )
    for _ in range(2):
        with pytest.raises(ValueError):
            probe.verify_inventory(tmp_path, receipt, __version__, expected)
    if fault == "missing":
        with pytest.raises(ValueError):
            probe.verify_inventory(tmp_path, receipt, __version__, None)
        probe.verify_inventory(tmp_path, receipt, "1.0.0", None)


def _build(build: Path, version: str) -> Path:
    """Construct inert artifact sets and installed metadata without running an installer."""
    for kind in ("direct", "rebuilt"):
        directory = build / kind
        directory.mkdir(parents=True)
        for name in check.files(kind, version):
            (directory / name).write_text(name)
    (build / "constraints.txt").write_text(check.export())
    for profile, inventory in check.expected_profiles(version).items():
        for kind in ("direct", "rebuilt"):
            site = build / f"{kind}-{profile}" / "lib" / "python3.12" / "site-packages"
            for name, pin in inventory.items():
                package = site / f"{name}-1.dist-info"
                package.mkdir(parents=True)
                (package / "METADATA").write_text(f"Name: {name}\nVersion: {pin}\n")
    record = check.measure(build, version, "a" * 40, "b" * 64)
    manifest = build.with_suffix(".json")
    manifest.write_text(json.dumps(record))
    return manifest


@pytest.mark.parametrize("version", ["1.1.0", "1.1.1", "1.2.0"])
def test_retained_release(tmp_path: Path, version: str) -> None:
    """Bind prior artifacts and installed profiles to an independently kept record."""
    build = tmp_path / "build"
    manifest = _build(build, version)
    record = json.loads(manifest.read_bytes())
    sha = check.digest(manifest)
    assert check.retained(build, version, manifest, sha) == record
    with pytest.raises(ValueError):
        check.retained(build, version, manifest, "0" * 64)
    with pytest.raises(ValueError):
        check.retained(build, "1.3.0", manifest, sha)
    archive = next((build / "direct").glob("*.tar.gz"))
    saved = archive.read_bytes()
    archive.write_bytes(b"changed")
    with pytest.raises(ValueError):
        check.retained(build, version, manifest, sha)
    archive.write_bytes(saved)
    next((build / "rebuilt-tabular").rglob("METADATA")).unlink()
    with pytest.raises(ValueError):
        check.retained(build, version, manifest, sha)


@pytest.mark.parametrize(
    ("previous", "candidate"),
    [("1.1.0", "1.1.0"), ("1.2.0", "1.1.1"), ("../old", "1.1.1"), ("1.0.0", "1.1.1")],
)
def test_invalid_pair(previous: str, candidate: str) -> None:
    with pytest.raises(ValueError):
        driver.check_pair(previous, candidate)


def test_explicit_generations() -> None:
    driver.check_pair("1.0.0", "1.1.0")
    driver.check_pair("1.1.0", "1.1.1")
    driver.check_pair("1.1.1", "1.2.0")
    assert (
        check.VERSION == tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    )


def test_pair_stages_both_verified_generations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject mixed pins before installing anything. Check the bytes at the installer boundary."""
    old = tmp_path / "old"
    new = tmp_path / "new"
    first = _build(old, "1.1.0")
    second = _build(new, "1.1.1")
    historical = check.digest(first)
    candidate = check.digest(second)
    staged: list[tuple[str, str]] = []

    def inspect(folder: Path) -> dict[str, object]:
        """Stand in for the clean source identity of a future 1.1.1 checkout."""
        return check.measure(folder, "1.1.1", "a" * 40, "b" * 64)

    def verify_staged(root: Path, previous: Release, current: Release) -> None:
        """Read both sets from the disposable staging area."""
        for label, release in (("previous", previous), ("candidate", current)):
            target = root.parent / label
            assert {file.name for file in target.iterdir()} == {
                wheel(name, release.version) for name in PACKAGES
            }
            for name in PACKAGES:
                assert check.digest(target / wheel(name, release.version)) == release.pins[name]
        staged.append((previous.version, current.version))

    monkeypatch.setattr(driver, "VERSION", "1.1.1")
    monkeypatch.setattr(driver, "inspect_build", inspect)
    monkeypatch.setattr(driver, "exercise", verify_staged)

    def run(prior_pin: str, current_pin: str) -> None:
        driver.rehearse(
            old,
            new,
            second,
            current_pin,
            previous_version="1.1.0",
            previous_manifest=first,
            previous_sha256=prior_pin,
            candidate_version="1.1.1",
        )

    for before, after in (
        (candidate, historical),
        (historical, historical),
        (historical, "0" * 64),
    ):
        with pytest.raises(ValueError):
            run(before, after)
    assert not staged
    run(historical, candidate)
    assert staged == [("1.1.0", "1.1.1")]


def test_restore_reconciles_inventory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unrelated inventory digest invalidates a real restored workspace."""
    from ml_adapters import authority

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(authority, "_now", lambda: probe.DUE)
    root = tmp_path / "restored"
    probe.create(root)
    probe.reconcile(root, "restore", __version__)
    prior = Path("prior.json")
    saved = prior.read_bytes()
    record = json.loads(saved)
    assert record["inventory"] != "a" * 64
    record["inventory"] = "a" * 64
    prior.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Historical inventory changed"):
        probe.reconcile(root, "restore", __version__)
    prior.write_bytes(saved)
    probe.reconcile(root, "restore", __version__)


def test_cli_defaults_preserve_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    """Omitting both versions selects the original control even after a version bump."""
    import sys
    from unittest.mock import Mock

    observe = Mock()
    monkeypatch.setattr(driver, "VERSION", "1.1.1")
    monkeypatch.setattr(driver, "rehearse", observe)
    monkeypatch.setattr(sys, "argv", ["generation", "old", "new", "manifest", "--sha256", "a" * 64])
    driver.main()
    assert observe.call_args.kwargs["candidate_version"] == "1.1.0"
    sys.argv.extend(["--previous-version", "1.1.0"])
    driver.main()
    assert observe.call_args.kwargs["candidate_version"] == "1.1.1"
