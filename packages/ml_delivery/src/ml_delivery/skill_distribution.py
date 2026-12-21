"""Distribute reviewed local bundles with hosts closed in a private project.

Plan and verify are read-only. Apply only the reviewed plan ID. After an
interruption, repeat apply with that ID to reconcile, then plan again.
Verification concerns local ownership only. Live discovery remains untested.
"""

import argparse
import fcntl
import hashlib
import itertools
import json
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

VERSION = "0.5.0"
PIN = "0b701d252eeb10b548f789232582976cd314fb3410680c49fee480cb456420ea"
PIN_0_4_0 = "431d56a2db0c6a567d7ffb3997c13020cbb9094aa676f5d9b2a75df04a22caa6"
PIN_0_3_0 = "09f57117b885edf706f013b96973961cd3d73f7946eef1def97a24557818e9b2"
PREVIEW_PIN = "46ec54fd06fa852a51b1e3ff07dc9237ed9c2d5bae5b3871875d1023c099bc89"
PRIOR_PIN = "9435c840d8f88dea9071215c8c32a02993964074fa461236dcb2822aa2a76e08"
AGENTS = ".agents/skills"
CLAUDE = ".claude/skills"
HOSTS = {"agy": AGENTS, "app": AGENTS, "claude": CLAUDE, "codex": AGENTS}
STATE = ".ml-skills"
type Record = dict[str, Any]
type Files = dict[str, bytes]


def _bytes(value: object) -> bytes:
    """Encode a canonical JSON identity."""
    return json.dumps(value, sort_keys=True).encode()


def _hash(data: bytes) -> str:
    """Digest exact bytes, including trailing newlines."""
    return hashlib.sha256(data).hexdigest()


def _catalog() -> dict[str, Files]:
    """Pin all reviewed package bytes, including the common reference."""
    base = Path(__file__).with_name("analyst_skills")
    raw = {p.relative_to(base).as_posix(): p.read_bytes() for p in base.rglob("*") if p.is_file()}
    current = _bundle(raw, PIN)
    prior = raw.copy()
    for name in ("ml-monitor", "ml-run"):
        prior[name + "/SKILL.md.in"] = (
            base.parent / "prior_skills" / "0.4.0" / (name + ".in")
        ).read_bytes()
    previousPIN_0_4_0 = _bundle(prior, PIN_0_4_0)
    for name in ("ml-score", "ml-analyze", "ml-compare"):
        prior[name + "/SKILL.md.in"] = (
            base.parent / "prior_skills" / "0.3.0" / (name + ".in")
        ).read_bytes()
    previousPIN_0_3_0 = _bundle(prior, PIN_0_3_0)
    for name in ("ml-run", "ml-report", "ml-verify"):
        prior[name + "/SKILL.md.in"] = (
            base.parent / "prior_skills" / "0.2.0" / (name + ".in")
        ).read_bytes()
    preview = _bundle(prior, PREVIEW_PIN)
    for name in ("ml-design", "ml-check-data"):
        prior[name + "/SKILL.md.in"] = (
            base.parent / "prior_skills" / "0.1.0" / (name + ".in")
        ).read_bytes()
    return {
        "0.5.0": current,
        "0.4.0": previousPIN_0_4_0,
        "0.3.0": previousPIN_0_3_0,
        "0.2.0": preview,
        "0.1.0": _bundle(prior, PRIOR_PIN),
    }


def _bundle(raw: Files, pin: str) -> Files:
    """Rebuild only a reviewed version from exact packaged source bytes."""
    if _hash(_bytes({name: _hash(data) for name, data in raw.items()})) != pin:
        raise ValueError("Unreviewed bundle metadata or content")
    files = {}
    for name, data in raw.items():
        if name.endswith("/SKILL.md.in"):
            key = name.removesuffix(".in")
            files[key] = data.replace(b"](contract.md)", b"](references/contract.md)")
            files[key.removesuffix("SKILL.md") + "references/contract.md"] = raw[
                "references/contract.md"
            ]
    return files


@contextmanager
def _lock(project: Path) -> Iterator[None]:
    """Use the private project directory as a stable nonblocking lock, even before setup."""
    root = project.absolute()
    if root.resolve(strict=True) != root or root in (Path.home().resolve(), Path("/")):
        raise ValueError("Choose an existing private project without links")
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def _path(root: Path, relative: str) -> Path:
    """Check exact spelling and reject links on every fixed path component."""
    path = root
    for part in Path(relative).parts:
        try:
            hits = [p for p in path.iterdir() if p.name.casefold() == part.casefold()]
        except FileNotFoundError:
            break
        if not hits:
            break
        if len(hits) != 1 or hits[0].name != part or hits[0].is_symlink():
            raise ValueError("Link or case collision")
        path = hits[0]
    return root / relative


def _read(path: Path) -> bytes | None:
    """Allow missing files, never linked or special files."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 1024 * 1024:
        raise ValueError("Unexpected file")
    return path.read_bytes()


def _receipt(hosts: set[str], version: str, catalog: dict[str, Files]) -> Record:
    """Derive the complete permitted path inventory from trusted content."""
    if not hosts <= HOSTS.keys() or version not in catalog:
        raise ValueError("Unknown host or unavailable local version")
    files = {
        f"{HOSTS[host]}/{key}": _hash(data)
        for host in sorted(hosts)
        for key, data in catalog[version].items()
    }
    return {
        "schema": "ml-skills/1",
        "minimum_workflow": "workflow/1",
        "version": version,
        "hosts": sorted(hosts),
        "files": dict(sorted(files.items())),
    }


def _validate(record: object, catalog: dict[str, Files]) -> Record:
    """Never take ownership instructions or paths from unverified metadata."""
    if (
        isinstance(record, dict)
        and isinstance(record.get("hosts"), list)
        and isinstance(record.get("version"), str)
    ):
        hosts = record["hosts"]
        if all(isinstance(h, str) for h in hosts):
            canonical = _receipt(set(hosts), record["version"], catalog)
            if record == canonical:
                return canonical
    raise ValueError("Unknown ownership receipt")


def _current(root: Path, catalog: dict[str, Files]) -> Record:
    """Read an exact receipt, allowing a pristine project."""
    data = _read(_path(root, STATE + "/receipt.json"))
    if data is None:
        return _receipt(set(), VERSION, catalog)
    record = _validate(json.loads(data), catalog)
    if data != _bytes(record):
        raise ValueError("Noncanonical receipt")
    return record


def _tree(path: Path) -> dict[str, str]:
    """Hash exactly one bundle and refuse empty or additional directories."""
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return {}
    if (
        not stat.S_ISDIR(mode)
        or {p.name for p in path.iterdir()} != {"SKILL.md", "references"}
        or not stat.S_ISDIR((path / "references").lstat().st_mode)
        or [p.name for p in (path / "references").iterdir()] != ["contract.md"]
    ):
        raise ValueError("Unexpected bundle or unowned target")
    result = {}
    for name in ("SKILL.md", "references/contract.md"):
        data = _read(path / name)
        if data is None:
            raise ValueError("Missing file")
        result[name] = _hash(data)
    return result


def _bundles(record: Record) -> dict[str, dict[str, str]]:
    """Group approved file names by the unit of atomic rename."""
    result: dict[str, dict[str, str]] = {}
    for path, digest in record["files"].items():
        owner, name = "/".join(path.split("/")[:3]), "/".join(path.split("/")[3:])
        result.setdefault(owner, {})[name] = digest
    return result


def _inspect(root: Path, old: Record, new: Record, catalog: dict[str, Files]) -> None:
    """Check all touched paths, the managed inventory and visible external scopes."""
    owned = _bundles(old)
    # Absence from the receipt cannot grant ownership, even in the other layout.
    recognized = {
        f"{folder}/{key.split('/')[0]}"
        for folder in set(HOSTS.values())
        for files in catalog.values()
        for key in files
    }
    for target in sorted(recognized - owned.keys()):
        if _path(root, target).exists():
            raise ValueError("Found unowned analyst bundle")
    targets = owned.keys() | _bundles(new).keys()
    for target in sorted(owned):
        if _tree(_path(root, target)) != owned.get(target, {}):
            raise ValueError("Changed or unowned target")
    data = _read(_path(root, ".devloop/manifest.json"))
    if data is not None:
        manifest = json.loads(data)
        if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
            raise ValueError("Unknown managed inventory")
        for key in manifest["files"]:
            if not isinstance(key, str) or Path(key).is_absolute() or ".." in Path(key).parts:
                raise ValueError("Invalid managed path")
            path = Path(key.casefold())
            if any(
                path.is_relative_to(t) or Path(t).is_relative_to(path) for t in targets | {STATE}
            ):
                raise ValueError("Refusing managed target")
    hosts = set(new["hosts"])
    folders = {HOSTS[h] for h in hosts}
    extra: set[str] = set()
    if "codex" in hosts:
        extra.update((".codex/skills", AGENTS))
    if hosts & {"app", "agy"}:
        extra.update((".gemini/skills", ".gemini/config/skills", ".gemini/antigravity/skills"))
        folders.add(".agent/skills")
    if "agy" in hosts:
        extra.add(".gemini/antigravity-cli/skills")
    if "claude" in hosts:
        extra.update((CLAUDE, ".claude/commands"))
        folders.add(".claude/commands")
    scopes = {(p, f) for p in root.parents for f in folders}
    scopes.update((root, f) for f in folders if f not in HOSTS.values())
    scopes.update((Path.home(), f) for f in extra)
    names = {Path(t).name for t in targets}
    for parent, folder in scopes:
        scope = _path(parent, folder)
        try:
            if any(p.name.casefold().removesuffix(".md") in names for p in scope.iterdir()):
                raise ValueError("Visible name collision")
        except FileNotFoundError:
            continue


def _id(root: Path, old: Record, new: Record) -> str:
    """Bind the proposal to the project and both exact inventories."""
    info = root.stat()
    return _hash(_bytes([info.st_dev, info.st_ino, old, new]))


def _ready(root: Path, catalog: dict[str, Files]) -> Record:
    """Keep interrupted transitions visible until the same plan is reconciled."""
    if _path(root, STATE + "/pending").exists():
        raise ValueError("Transaction pending. Repeat apply with the same plan ID")
    return _current(root, catalog)


def plan(
    project: Path, hosts: list[str], *, remove: bool = False, version: str | None = None
) -> Record:
    """Preview a deterministic file diff. Removal retains other consumers."""
    root = project.absolute()
    requested = set(hosts)
    if "antigravity" in requested:
        requested = (requested - {"antigravity"}) | {"app", "agy"}
    if not requested or not requested <= HOSTS.keys() or (remove and version is not None):
        raise ValueError("Invalid host or option")
    with _lock(root):
        catalog = _catalog()
        old = _ready(root, catalog)
        current = set(old["hosts"])
        new = _receipt(
            current - requested if remove else current | requested,
            version if version is not None else old["version"],
            catalog,
        )
        _inspect(root, old, new, catalog)
        changes = {
            p: [old["files"].get(p), new["files"].get(p)]
            for p in sorted(old["files"].keys() | new["files"].keys())
            if old["files"].get(p) != new["files"].get(p)
        }
        return {
            "plan_id": _id(root, old, new),
            "changes": changes,
            "hosts": new["hosts"],
            "version": new["version"],
            "qualified": False,
        }


def verify(project: Path) -> Record:
    """Validate committed records and exact owned bytes without starting a host."""
    root = project.absolute()
    with _lock(root):
        catalog = _catalog()
        record = _ready(root, catalog)
        _inspect(root, record, record, catalog)
        return {"state": "verified" if record["hosts"] else "absent", "qualified": False, **record}


def _move(source: Path, target: Path) -> None:
    """Publish one already verified bundle or the receipt on the same filesystem."""
    source.rename(target)


def _changes(old: Record, new: Record) -> list[str]:
    """Return the ordered units that require a physical change."""
    a, b = _bundles(old), _bundles(new)
    return sorted(p for p in a.keys() | b.keys() if a.get(p) != b.get(p))


def _prepare(root: Path, old: Record, new: Record, files: Files) -> Path:
    """Atomically expose one complete recovery journal outside discovery."""
    state = root / STATE
    state.mkdir(exist_ok=True, mode=0o700)
    pending = state / "pending"
    with TemporaryDirectory(dir=state) as directory:
        stage = Path(directory) / "stage"
        stage.mkdir()
        (stage / "journal").write_bytes(_bytes([old, new]))
        (stage / "receipt").write_bytes(_bytes(new))
        bundles = _bundles(new)
        for index, target in enumerate(_changes(old, new)):
            if target in bundles:
                item = stage / f"new-{index}"
                (item / "references").mkdir(parents=True)
                for name in bundles[target]:
                    (item / name).write_bytes(files[f"{Path(target).name}/{name}"])
                if _tree(item) != bundles[target]:
                    raise ValueError("Staged content mismatch")
        stage.rename(pending)
    return pending


def _recover(root: Path, plan_id: str, catalog: dict[str, Files]) -> Record:
    """Resume rollback or finish cleanup, preserving every unexpected edit."""
    pending = _path(root, STATE + "/pending")
    raw = _read(pending / "journal")
    pair = json.loads(raw or b"null")
    if not isinstance(pair, list) or len(pair) != 2 or _bytes(pair) != raw:
        raise ValueError("Invalid journal")
    old, new = (_validate(entry, catalog) for entry in pair)
    if _read(_path(root, STATE + "/receipt.json")) is None:
        # A first installation binds the pristine state under the original
        # catalog. A nonempty membership must always have its own receipt.
        if old["hosts"] or not new["hosts"]:
            raise ValueError("Missing ownership receipt")
        current = old
    else:
        current = _current(root, catalog)
    if old == new or plan_id != _id(root, old, new) or current not in (old, new):
        raise ValueError("Unknown pending plan")
    committed = current == new
    a, b = _bundles(old), _bundles(new)
    expected = {"journal"}
    if not committed:
        expected.add("receipt")
        if _read(pending / "receipt") != _bytes(new):
            raise ValueError("Staged receipt changed")
    for i, target in enumerate(_changes(old, new)):
        live = _path(root, target)
        backup, staged = pending / f"old-{i}", pending / f"new-{i}"
        if not committed:
            found = _tree(live)
            if staged.is_symlink() or backup.is_symlink():
                raise ValueError("Linked transaction path")
            if found and found == b.get(target) and not staged.exists():
                live.rename(staged)
            if target in a and not live.exists() and _tree(backup) == a[target]:
                backup.rename(live)
        for path, inventory in ((backup, a), (staged, b)):
            if (path == backup) == committed and target in inventory:
                expected.add(path.name)
                if _tree(path) != inventory[target]:
                    raise ValueError("Transaction content changed")
    if {p.name for p in pending.iterdir()} != expected:
        raise ValueError("Unrecognized transaction file")
    _inspect(root, current, current, catalog)
    with TemporaryDirectory(dir=root / STATE) as cleanup:
        pending.rename(Path(cleanup) / "complete")
    return {"state": "committed" if committed else "restored", "qualified": False, **current}


def apply(project: Path, plan_id: str) -> Record:
    """Recompute an approved transition under lock. Recover a matching interrupted plan."""
    root = project.absolute()
    with _lock(root):
        catalog = _catalog()
        if _path(root, STATE + "/pending").exists():
            return _recover(root, plan_id, catalog)
        old = _current(root, catalog)
        # Enumerate the bounded host subsets so planning never writes a ticket.
        candidates = (
            _receipt(set(group), version, catalog)
            for version in catalog
            for n in range(len(HOSTS) + 1)
            for group in itertools.combinations(HOSTS, n)
        )
        new = next((r for r in candidates if _id(root, old, r) == plan_id), None)
        if new is None:
            raise ValueError("Unknown or stale plan")
        _inspect(root, old, new, catalog)
        if old == new:
            return {"state": "unchanged", "qualified": False, **old}
        pending = _prepare(root, old, new, catalog[new["version"]])
        try:
            for i, target in enumerate(_changes(old, new)):
                live = _path(root, target)
                live.parent.mkdir(parents=True, exist_ok=True)
                if live.exists():
                    _move(live, pending / f"old-{i}")
                staged = pending / f"new-{i}"
                if staged.exists():
                    _move(staged, live)
            _inspect(root, new, new, catalog)
            _move(pending / "receipt", root / STATE / "receipt.json")
        except (OSError, ValueError):
            _recover(root, plan_id, catalog)
            raise
        return _recover(root, plan_id, catalog)


def main() -> None:
    """Expose a separate offline utility. Do not print local paths or raw exceptions."""
    parser = argparse.ArgumentParser(prog="ml-skills", description=__doc__)
    operations = parser.add_subparsers(dest="operation", required=True)
    for operation in ("plan", "apply", "verify"):
        command = operations.add_parser(operation)
        command.add_argument("--project", required=True, type=Path)
        if operation == "plan":
            command.add_argument("--hosts", required=True)
            command.add_argument("--remove", action="store_true")
            command.add_argument("--version")
        if operation == "apply":
            command.add_argument("--plan-id", required=True)
    args = parser.parse_args()
    try:
        if args.operation == "plan":
            result = plan(
                args.project, args.hosts.split(","), remove=args.remove, version=args.version
            )
        elif args.operation == "apply":
            result = apply(args.project, args.plan_id)
        else:
            result = verify(args.project)
    except (OSError, ValueError, RecursionError) as error:
        message = str(error) if type(error) is ValueError else "Project or inventory unavailable"
        parser.error(message)
    print(json.dumps(result, sort_keys=True))
