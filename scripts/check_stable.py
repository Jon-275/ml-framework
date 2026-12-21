"""Verify the pinned local 1.0 artifacts and optionally repeat the offline rehearsal."""

import argparse
import hashlib
import re
from pathlib import Path

from scripts.qualify_candidate import LOCK, Release, qualify, wheel
from scripts.verify_install import HISTORICAL_PACKAGES, ROOT

VERSION = "1.0.0"
MANIFEST = ROOT / "scripts/fixtures/stable-sha256.txt"
WHEELS = {name: wheel(name, VERSION) for name in HISTORICAL_PACKAGES}
ARCHIVES = {f"{name}-{VERSION}.tar.gz" for name in HISTORICAL_PACKAGES}


def read_pins() -> dict[str, str]:
    """Require a complete manifest from the reviewed checkout, independent of the build."""
    expected = {"constraints.txt"} | {f"direct/{f}" for f in ARCHIVES.union(WHEELS.values())}
    pins: dict[str, str] = {}
    for line in MANIFEST.read_text().splitlines():
        digest, _, name = line.partition("  ")
        if name not in expected or name in pins or not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError("Invalid release manifest")
        pins[name] = digest
    if pins.keys() != expected or pins["constraints.txt"] != LOCK:
        raise ValueError("Incomplete manifest or different constraints")
    return pins


def check_file(path: Path, expected: str) -> None:
    """Verify a named local file without extracting or executing untrusted content."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular file")
    with path.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != expected:
            raise ValueError("Artifact digest mismatch")


def verify(build: Path) -> Release:
    """Bind both build paths to one reviewed set, ignoring self-reported inspection data."""
    pins = read_pins()
    if build.is_symlink():
        raise ValueError("Linked build folder")
    check_file(build / "constraints.txt", pins["constraints.txt"])
    for directory in ("direct", "rebuilt"):
        folder = build / directory
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError("Missing or linked package folder")
        expected = set(WHEELS.values())
        if directory == "direct":
            expected.update(ARCHIVES)
        if {f.name for f in folder.iterdir() if f.name != ".gitignore"} != expected:
            raise ValueError("Unexpected package set")
        for name in sorted(expected):
            check_file(folder / name, pins[f"direct/{name}"])
    return Release(VERSION, {name: pins[f"direct/{file}"] for name, file in WHEELS.items()})


def rehearse(prior: Path, build: Path) -> Path:
    """Recheck the wheel bytes during private staging before any installation."""
    return qualify(prior, build, verify(build))


def main() -> None:
    """Print a completion message only for a fully checked set or successful drill."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--rehearse", type=Path, metavar="PRIOR")
    args = parser.parse_args()
    try:
        if args.rehearse is None:
            verify(args.build)
            print("1.0.0 matched five wheel pairs, five archives and the constraints.")
        else:
            print(rehearse(args.rehearse, args.build))
    except (OSError, ValueError) as exc:
        detail = str(exc) if type(exc) is ValueError else "Check the input files."
        parser.exit(1, f"Verification stopped. {detail}\n")


if __name__ == "__main__":
    main()
