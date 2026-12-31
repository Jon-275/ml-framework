"""Compare a clean checkout, both builds and profile installations to a trusted manifest."""

import argparse
import hashlib
import json
import re
import stat
import subprocess
import tomllib
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from scripts.verify_install import (
    HISTORICAL_PACKAGES,
    HISTORICAL_PROFILES,
    ROOT,
    WORKFLOW_PACKAGES,
    WORKFLOW_PROFILES,
)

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


def pinned_bytes(path: Path, pin: object) -> bytes:
    """Read the exact regular-file bytes authenticated by the independent pin."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular file")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != pin:
        raise ValueError("File differs from retained pin")
    return data


def files(
    kind: str, version: str = VERSION, *, packages: tuple[str, ...] = HISTORICAL_PACKAGES
) -> set[str]:
    """Name the exact artifacts expected for this version."""
    names = {f"{pkg}-{version}-py3-none-any.whl" for pkg in packages}
    if kind == "direct":
        names.update(f"{pkg}-{version}.tar.gz" for pkg in packages)
    return names


def artifacts(
    folder: Path, version: str = VERSION, *, packages: tuple[str, ...] = HISTORICAL_PACKAGES
) -> dict[str, str]:
    """Require one archive per declared package and identical pairs of wheels."""
    pins: dict[str, str] = {}
    if folder.is_symlink():
        raise ValueError("Linked build")
    for kind in ("direct", "rebuilt"):
        root = folder / kind
        if root.is_symlink() or {p.name for p in root.iterdir()} - {".gitignore"} != files(
            kind, version, packages=packages
        ):
            raise ValueError("Unexpected package set")
        for name in files(kind, version, packages=packages):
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
    for entry in directory.iterdir():
        name = entry.name.lower()
        if not name.endswith((".dist-info", ".egg-info")) and not (
            name == "egg-info" and directory.name.lower().endswith(".egg")
        ):
            continue
        mode = entry.lstat().st_mode
        if stat.S_ISREG(mode) and name.endswith(".egg-info"):
            continue  # Older installations store the headers in the egg-info file itself.
        if not stat.S_ISDIR(mode):
            raise ValueError("Expected regular distribution metadata")
        # The standard reader can fall back to PKG-INFO when METADATA is empty.
        found = False
        for filename in ("METADATA", "PKG-INFO"):
            try:
                mode = (entry / filename).lstat().st_mode
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(mode):
                raise ValueError("Expected regular distribution metadata")
            found = True
        if not found:
            raise ValueError("Missing regular distribution metadata")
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
    return measure(folder, VERSION, revision, digest(ROOT / "uv.lock"), workflow=True)


def expected_profiles(version: str, *, workflow: bool = False) -> dict[str, dict[str, str]]:
    """Keep transitive dependencies fixed and change only the workspace distributions."""
    profiles = {}
    matrix = WORKFLOW_PROFILES if workflow else HISTORICAL_PROFILES
    for profile in matrix:
        package = PROFILES.get(profile, "ml-reporting" if profile == "reporting" else "ml-delivery")
        extra = [
            arg for key in ("forecast", "notebook") if key in profile for arg in ("--extra", key)
        ]
        expected = pins(export("--package", package, *extra))
        if profile == "tabular-requests":
            expected.update(pins(export("--package", "ml-adapters", "--extra", "requests")))
        for name in matrix[profile]:
            expected[canonicalize_name(name)] = version
        profiles[profile] = expected
    return profiles


def measure(
    folder: Path, version: str, revision: str, lock: str, *, workflow: bool = False
) -> dict[str, object]:
    """Measure local artifacts and profiles for a separately identified source."""
    hashes = artifacts(
        folder, version, packages=WORKFLOW_PACKAGES if workflow else HISTORICAL_PACKAGES
    )
    constraints = folder / "constraints.txt"
    if digest(constraints) != hashlib.sha256(export().encode()).hexdigest():
        raise ValueError("Constraints differ from locked export")
    profiles = expected_profiles(version, workflow=workflow)
    verify_inventories(folder, profiles)
    return dict(
        version=version,
        revision=revision,
        lock=lock,
        constraints=digest(constraints),
        artifacts=hashes,
        profiles=profiles,
    )


def verify_inventories(folder: Path, profiles: dict[str, dict[str, str]]) -> None:
    """Read both installations independently of the build's inspection report."""
    for profile, expected in profiles.items():
        for kind in ("direct", "rebuilt"):
            directory = folder / f"{kind}-{profile}" / "lib" / "python3.12" / "site-packages"
            if directory.resolve() != directory.absolute() or installed(directory) != expected:
                raise ValueError(f"Unexpected inventory in {kind} {profile}")


def _unique(items: list[tuple[str, object]]) -> dict[str, object]:
    """Reject ambiguous keys at any level of a retained manifest."""
    values = dict(items)
    if len(items) != len(values):
        raise ValueError("Duplicate key in manifest")
    return values


def _inventory(
    raw: object, members: tuple[str, ...], version: str, external: dict[str, str]
) -> dict[str, str]:
    """Require each workspace member at the reviewed version and every other pin in constraints."""
    if not isinstance(raw, dict):
        raise ValueError("Missing profile inventory")
    local = {canonicalize_name(name): version for name in members}
    expected: dict[str, str] = {}
    for name, pin in raw.items():
        if not isinstance(pin, str) or pin != local.get(name, external.get(name)):
            raise ValueError("Unexpected profile dependency")
        expected[name] = pin
    if not local.keys() <= expected.keys():
        raise ValueError("Missing workspace member")
    return expected


def retained(
    folder: Path, version: str, manifest: Path, sha256: str, *, workflow: bool = False
) -> dict[str, object]:
    """Verify both builds against independent pins, even after the checkout lock changes."""
    record = json.loads(pinned_bytes(manifest, sha256), object_pairs_hook=_unique)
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
    matrix = WORKFLOW_PROFILES if workflow else HISTORICAL_PROFILES
    if (
        workflow
        and version not in {"1.5.0", "1.5.1", "1.5.2"}
        and not re.fullmatch(r"1\.([1-9][0-9]*|0)\.(0|[1-9][0-9]*)\.dev(0|[1-9][0-9]*)", version)
    ):
        raise ValueError("Expected a supported workflow version")
    raw = record.get("profiles")
    if not isinstance(raw, dict) or raw.keys() != matrix.keys():
        raise ValueError("Unexpected profile set")
    hashes = artifacts(folder, version, packages=matrix["tabular"])
    constraints = folder / "constraints.txt"
    external = pins(pinned_bytes(constraints, record.get("constraints")).decode())
    if any(canonicalize_name(name) in external for name in WORKFLOW_PACKAGES):
        raise ValueError("Workspace package in external constraints")
    profiles = {
        key: _inventory(raw[key], members, version, external) for key, members in matrix.items()
    }
    if workflow:
        slim = profiles["reporting"]
        if slim != {**profiles["contracts"], "ml-reporting": version} or (
            {"numpy", "pandas", "scikit-learn", "sklearn"} & slim.keys()
        ):
            raise ValueError("Unexpected reporting dependencies")
        for name, inventory in profiles.items():
            if name in ("tabular", "tabular-requests") and ("requests" in inventory) != (
                name == "tabular-requests"
            ):
                raise ValueError("Unexpected requests profile")
            if (
                "notebook" in name
                and not {"notebook", "ipykernel", "nbformat", "nbclient"} <= inventory.keys()
            ):
                raise ValueError("Missing notebook dependencies")
            if "forecast" in name and not {"statsforecast", "mlforecast"} <= inventory.keys():
                raise ValueError("Missing forecast dependencies")
    verify_inventories(folder, profiles)
    observed: dict[str, object] = dict(
        version=version,
        revision=revision,
        lock=lock,
        constraints=digest(constraints),
        artifacts=hashes,
        profiles=profiles,
    )
    match(manifest, sha256, observed)
    return observed


def match(manifest: Path, sha256: str, observed: object) -> None:
    """Require an independently retained manifest hash and the same measured facts."""
    if json.loads(pinned_bytes(manifest, sha256), object_pairs_hook=_unique) != observed:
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
        print("Matched artifact set and all profile installations")


if __name__ == "__main__":
    main()
