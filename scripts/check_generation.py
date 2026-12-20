"""Upgrade a stopped synthetic 1.0.0 copy and independently restore the prior pair."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from packaging.utils import canonicalize_name

from scripts.check_enhancement import VERSION, digest, export, inspect_build, match, pins
from scripts.check_stable import verify
from scripts.qualify_candidate import LOCK, Release, install, run, same, stage, wheel
from scripts.verify_install import PACKAGES

PROBE = Path(__file__).with_name("generation_probe.py").resolve()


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
    expected = pins(export("--package", "ml-delivery"))
    expected.update({canonicalize_name(n): release.version for n in PACKAGES})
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
    run(root, python, "-BI", PROBE, "create")
    backup = root / "backup"
    saved = fingerprint(backup)
    copy_stopped(backup, root / "current", saved)
    software(root, python, "candidate", candidate)
    run(root, python, "-BI", PROBE, "upgrade")
    current = fingerprint(root / "current")
    copy_stopped(backup, root / "restored", saved)
    restored = root / "original/bin/python"
    software(root, restored, "previous", previous)
    run(root, restored, "-BI", PROBE, "restore")
    if fingerprint(backup) != saved or fingerprint(root / "current") != current:
        raise ValueError("Restore altered another generation")
    run(root, python, "-BI", PROBE, "reopen")


def rehearse(old: Path, new: Path, manifest: Path, sha256: str) -> None:
    """Stage only verified wheels and use identical external constraints."""
    previous = verify(old)
    observed = inspect_build(new)
    match(manifest, sha256, observed)
    hashes = observed["artifacts"]
    if not isinstance(hashes, dict):
        raise ValueError("Missing artifacts")
    candidate = Release(VERSION, {n: hashes["direct/" + wheel(n, VERSION)] for n in PACKAGES})
    with TemporaryDirectory() as folder:
        base = Path(folder).resolve()
        stage(new / "constraints.txt", base / "constraints.txt", LOCK)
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
    args = parser.parse_args()
    rehearse(args.previous, args.candidate, args.manifest, args.sha256)
    print("Upgrade, prior-pair restore and current reopen passed")


if __name__ == "__main__":
    main()
