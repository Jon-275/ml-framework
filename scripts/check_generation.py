"""Upgrade a stopped synthetic copy and independently restore the prior pair."""

import argparse
import re
import shutil
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

from packaging.utils import canonicalize_name
from packaging.version import Version

from scripts.check_enhancement import (
    VERSION,
    digest,
    inspect_build,
    match,
    pinned_bytes,
    pins,
    retained,
)
from scripts.check_stable import verify
from scripts.qualify_candidate import Release, install, run, same, stage, wheel
from scripts.verify_install import HISTORICAL_PACKAGES

PROBE = Path(__file__).with_name("generation_probe.py").resolve()


class ProfileBuild(NamedTuple):
    """Bind one stopped installation tree to its independently reviewed manifest pin."""

    folder: Path
    version: str
    manifest: Path
    sha256: str


def qualify_profiles(
    previous: ProfileBuild,
    candidate: ProfileBuild,
    *,
    reviewed_changes: Mapping[str, tuple[str | None, str | None]],
) -> None:
    """Check the 1.4.0 and workflow matrices without installing or modifying either.

    Supply the externally reviewed dependency changes as canonical names and
    (previous, candidate) versions. None means absent. Any mismatch blocks rehearsal.
    """
    if previous.version != "1.4.0" or Version(candidate.version) <= Version(previous.version):
        raise ValueError("Expected a development build after 1.4.0")
    old = retained(*previous)
    new = retained(*candidate, workflow=True)
    if old["revision"] == new["revision"] or old["lock"] == new["lock"]:
        raise ValueError("Expected independent source and lock identities")
    before, after = (
        pins(pinned_bytes(build.folder / "constraints.txt", record["constraints"]).decode())
        for build, record in ((previous, old), (candidate, new))
    )
    changed = {
        name: (before.get(name), after.get(name))
        for name in before.keys() | after.keys()
        if before.get(name) != after.get(name)
    }
    if changed != reviewed_changes:
        raise ValueError("Unexpected dependency changes")


def fingerprint(root: Path) -> dict[str, str]:
    """Identify all files in our private stopped workspace, including the journals."""
    if not root.is_dir() or root.is_symlink():
        raise ValueError("Expected a stopped directory")
    result = {}
    for item in root.rglob("*"):
        if item.is_symlink() or not item.is_dir():
            result[item.relative_to(root).as_posix()] = digest(item)
    return result


def copy_stopped(source: Path, dest: Path, expected: dict[str, str]) -> None:
    """Check both sides of the copy before any application opens it."""
    if not expected or fingerprint(source) != expected:
        raise ValueError("Backup changed")
    shutil.copytree(source, dest)
    if fingerprint(dest) != expected:
        raise ValueError("Incomplete recovery")


def software(root: Path, python: Path, name: str, release: Release) -> None:
    """Install or upgrade the tabular profile and check the entire environment."""
    if release.tabular is None:
        raise ValueError("Missing tabular inventory")
    expected = release.tabular.copy()
    expected.update({canonicalize_name(n): release.version for n in HISTORICAL_PACKAGES})
    found = install(root, python, name, "tabular", release)
    actual: dict[str, str] = {canonicalize_name(n): v for n, v in found.items()}
    if len(actual) != len(found):
        raise ValueError("Ambiguous package")
    same(expected, actual)


def exercise(root: Path, previous: Release, candidate: Release) -> None:
    """Use separate interpreters, one immutable backup and an independent destination."""
    root.mkdir()
    (root / ".generation-trial").touch()
    python = root / "upgraded/bin/python"
    software(root, python, "previous", previous)

    def probe(interpreter: Path, mode: str) -> None:
        """Start an isolated process for each recovery step with both intended versions."""
        run(root, interpreter, "-BI", PROBE, mode, previous.version, candidate.version)

    probe(python, "create")
    backup = root / "backup"
    saved = fingerprint(backup)
    copy_stopped(backup, root / "current", saved)
    software(root, python, "candidate", candidate)
    probe(python, "interrupt")
    probe(python, "upgrade")
    current = fingerprint(root / "current")
    copy_stopped(backup, root / "restored", saved)
    restored = root / "original/bin/python"
    software(root, restored, "previous", previous)
    probe(restored, "restore")
    if fingerprint(backup) != saved or fingerprint(root / "current") != current:
        raise ValueError("Restore altered another generation")
    for _ in range(2):
        probe(python, "reopen")


def check_pair(previous: str, candidate: str) -> None:
    """Keep the legacy control separate and allow only forward stable 1.x pairs."""
    for version in (previous, candidate):
        if not re.fullmatch(r"1\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", version):
            raise ValueError("Expected stable 1.x versions")
    if previous == "1.0.0" and candidate == "1.1.0":
        return
    if not Version("1.1.0") <= Version(previous) < Version(candidate):
        raise ValueError("Expected an explicit forward pair or the legacy control")


def verified_release(version: str, observed: dict[str, object]) -> Release:
    """Bind each wheel to the verified manifest for this generation."""
    hashes = observed["artifacts"]
    if observed["version"] != version or not isinstance(hashes, dict):
        raise ValueError("Missing or mismatched release artifacts")
    profiles = observed.get("profiles")
    if not isinstance(profiles, dict) or not isinstance(profiles.get("tabular"), dict):
        raise ValueError("Missing tabular inventory")
    wheels = {n: hashes["direct/" + wheel(n, version)] for n in HISTORICAL_PACKAGES}
    return Release(version, wheels, profiles["tabular"].copy())


def rehearse(
    old: Path,
    new: Path,
    manifest: Path,
    sha256: str,
    *,
    previous_version: str = "1.0.0",
    candidate_version: str = VERSION,
    previous_manifest: Path | None = None,
    previous_sha256: str | None = None,
) -> None:
    """Stage only verified wheels and use identical external constraints."""
    check_pair(previous_version, candidate_version)
    if previous_version == "1.0.0":
        if previous_manifest is not None or previous_sha256 is not None:
            raise ValueError("The legacy control uses the fixed 1.0.0 pins")
        previous = verify(old)
        observed = retained(new, candidate_version, manifest, sha256)
    else:
        if candidate_version != VERSION:
            raise ValueError("Candidate version differs from workspace")
        if previous_manifest is None or previous_sha256 is None or previous_sha256 == sha256:
            raise ValueError("Supply independent previous and candidate manifest pins")
        historical = retained(old, previous_version, previous_manifest, previous_sha256)
        previous = verified_release(previous_version, historical)
        observed = inspect_build(new)
        match(manifest, sha256, observed)
    candidate = verified_release(candidate_version, observed)
    constraints = observed["constraints"]
    if not isinstance(constraints, str) or digest(old / "constraints.txt") != constraints:
        raise ValueError("Expected identical external constraints")
    if previous_version == "1.0.0":
        # The fixed legacy manifest predates inventory records. Its paired release
        # uses the same verified constraints. Only the five local versions change.
        previous = previous._replace(tabular=candidate.tabular)
    with TemporaryDirectory() as folder:
        base = Path(folder).resolve()
        stage(new / "constraints.txt", base / "constraints.txt", constraints)
        for source, name, release in ((old, "previous", previous), (new, "candidate", candidate)):
            target = base / name
            target.mkdir()
            for package, pin in release.pins.items():
                filename = wheel(package, release.version)
                stage(source / "direct" / filename, target / filename, pin)
        exercise(base / "trial", previous, candidate)


def main() -> None:
    """Accept local builds and a retained pin, never a live workspace."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--previous-version", default="1.0.0")
    parser.add_argument("--candidate-version")
    parser.add_argument("--previous-manifest", type=Path)
    parser.add_argument("--previous-sha256")
    args = parser.parse_args()
    rehearse(
        args.previous,
        args.candidate,
        args.manifest,
        args.sha256,
        previous_version=args.previous_version,
        candidate_version=args.candidate_version
        if args.candidate_version is not None
        else ("1.1.0" if args.previous_version == "1.0.0" else VERSION),
        previous_manifest=args.previous_manifest,
        previous_sha256=args.previous_sha256,
    )
    print("Upgrade, prior-pair restore and current reopen passed")


if __name__ == "__main__":
    main()
