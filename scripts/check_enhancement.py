"""Compare a clean checkout, both builds and eight installations to a trusted manifest."""

import argparse
import hashlib
import json
import re
import subprocess
import tomllib
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from scripts.verify_install import PACKAGES, ROOT

VERSION: str = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
PROFILES = {
    "contracts": "ml-contracts",
    "engine": "ml-framework",
    "tabular": "ml-delivery",
    "forecast": "ml-delivery",
}


def digest(path: Path) -> str:
    """Digest a regular file without opening links or special devices."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular file")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def files(kind: str, version: str = VERSION) -> set[str]:
    """Name the exact artifacts expected for this version."""
    names = {f"{pkg}-{version}-py3-none-any.whl" for pkg in PACKAGES}
    if kind == "direct":
        names.update(f"{pkg}-{version}.tar.gz" for pkg in PACKAGES)
    return names


def artifacts(folder: Path, version: str = VERSION) -> dict[str, str]:
    """Require exactly five archives and identical pairs of wheels."""
    pins: dict[str, str] = {}
    if folder.is_symlink():
        raise ValueError("Linked build")
    for kind in ("direct", "rebuilt"):
        root = folder / kind
        if root.is_symlink() or {p.name for p in root.iterdir()} - {".gitignore"} != files(
            kind, version
        ):
            raise ValueError("Unexpected package set")
        for name in files(kind, version):
            value = digest(root / name)
            if kind == "rebuilt" and pins["direct/" + name] != value:
                raise ValueError("Rebuilt wheel differs")
            pins[f"{kind}/{name}"] = value
    return pins


def pins(export: str) -> dict[str, str]:
    """Resolve only exact, unambiguous pins for this host."""
    result: dict[str, str] = {}
    for line in export.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        req = Requirement(line)
        if req.marker and not req.marker.evaluate():
            continue
        name = canonicalize_name(req.name)
        match = re.fullmatch(r"==([a-zA-Z0-9.+!-]+)", str(req.specifier))
        if not match or name in result or req.url or req.extras:
            raise ValueError("Expected one exact version per distribution")
        result[name] = match[1]
    return result


def installed(directory: Path) -> dict[str, str]:
    """Read metadata directly, ignoring inventory claims from the build."""
    result: dict[str, str] = {}
    for item in metadata.distributions(path=[str(directory)]):
        fields = item.metadata
        names = fields.get_all("Name", [])
        versions = fields.get_all("Version", [])
        if len(names) != 1 or len(versions) != 1 or not versions[0]:
            raise ValueError("Ambiguous installed package")
        name = canonicalize_name(names[0], validate=True)
        if name in result:
            raise ValueError("Ambiguous installed package")
        result[name] = versions[0]
    return result


def export(*extra: str) -> str:
    """Export the reviewed dependency solution without altering the checkout."""
    return subprocess.check_output(
        ["uv", "export", "--locked", "--no-hashes", "--no-dev", "--no-emit-workspace", *extra],
        cwd=ROOT,
        text=True,
        env=offline_env(),
    )


def offline_env() -> dict[str, str]:
    """Keep the same export command header as verify_install."""
    import os

    return dict(os.environ, UV_OFFLINE="1")


def inspect_build(folder: Path) -> dict[str, object]:
    """Reconstruct all pins at the exact clean source, independently of inspection.json."""
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("Expected clean source")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    return measure(folder, VERSION, revision, digest(ROOT / "uv.lock"))


def expected_profiles(version: str) -> dict[str, dict[str, str]]:
    """Keep transitive dependencies fixed and change only the workspace distributions."""
    profiles = {}
    for profile, package in PROFILES.items():
        extra = ["--extra", "forecast"] if profile == "forecast" else []
        expected = pins(export("--package", package, *extra))
        for name in PACKAGES[: {"contracts": 1, "engine": 2}.get(profile, 5)]:
            expected[canonicalize_name(name)] = version
        profiles[profile] = expected
    return profiles


def measure(folder: Path, version: str, revision: str, lock: str) -> dict[str, object]:
    """Measure local artifacts and profiles for a separately identified source."""
    hashes = artifacts(folder, version)
    constraints = folder / "constraints.txt"
    if digest(constraints) != hashlib.sha256(export().encode()).hexdigest():
        raise ValueError("Constraints differ from locked export")
    profiles = expected_profiles(version)
    for profile, expected in profiles.items():
        for kind in ("direct", "rebuilt"):
            directory = folder / f"{kind}-{profile}" / "lib" / "python3.12" / "site-packages"
            if directory.resolve() != directory.absolute() or installed(directory) != expected:
                raise ValueError(f"Unexpected inventory in {kind} {profile}")
    return dict(
        version=version,
        revision=revision,
        lock=lock,
        constraints=digest(constraints),
        artifacts=hashes,
        profiles=profiles,
    )


def retained(folder: Path, version: str, manifest: Path, sha256: str) -> dict[str, object]:
    """Verify a historical build using its pinned source identity and local measurements."""
    if digest(manifest) != sha256:
        raise ValueError("Historical manifest differs from retained pin")
    record = json.loads(manifest.read_bytes())
    if not isinstance(record, dict) or record.get("version") != version:
        raise ValueError("Wrong historical version")
    revision, lock = record.get("revision"), record.get("lock")
    if (
        not isinstance(revision, str)
        or not re.fullmatch("[0-9a-f]{40}", revision)
        or not isinstance(lock, str)
        or not re.fullmatch("[0-9a-f]{64}", lock)
    ):
        raise ValueError("Missing historical source identity")
    observed = measure(folder, version, revision, lock)
    match(manifest, sha256, observed)
    return observed


def match(manifest: Path, sha256: str, observed: object) -> None:
    """Require an independently retained manifest hash and the same measured facts."""
    if digest(manifest) != sha256 or json.loads(manifest.read_bytes()) != observed:
        raise ValueError("Manifest or build differs from retained pins")


def main() -> None:
    """Capture an untrusted observation or verify against a reviewed record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("manifest", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sha256")
    mode.add_argument("--record", action="store_true")
    args = parser.parse_args()
    observed = inspect_build(args.folder)
    if args.record:
        with args.manifest.open("x") as output:
            print(json.dumps(observed, sort_keys=True, indent=2), file=output)
        print("Provisional manifest", digest(args.manifest))
    else:
        match(args.manifest, args.sha256, observed)
        print("Matched artifact set and all eight profile installations")


if __name__ == "__main__":
    main()
