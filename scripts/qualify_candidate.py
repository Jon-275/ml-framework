"""Rehearse the pinned local package transition and measure installed recovery offline."""

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

from scripts.verify_install import HISTORICAL_PACKAGES, HISTORICAL_PROFILES, PROBE, ROOT

OLD = "0.1.1"
NEW = "0.2.0.dev0"
PROFILES = {name: len(members) for name, members in HISTORICAL_PROFILES.items()}
PRIOR = {
    "ml_adapters": "4b3c070d45905ad72b64feeeed03d0a20119076bc69f30cd4b50095d7195ac2e",
    "ml_contracts": "5d726c0906a01b717e362c13e2673c07f5c7e9cb64c106e6b8175ecf293ccc2b",
    "ml_delivery": "e72979e75e7f6532366ee97d3831d25c0669f7fd42d3fc5bb34159f412a1cfd6",
    "ml_framework": "09dd6d479d91e40026fc5880a9f762140551eeb94ae49b000ec4e2bbcdc60a18",
    "ml_http": "059164828b5493a472241c051d1fb7eedcfa73b0a79696f9795d826b3f0eddd4",
}
CANDIDATE = {
    "ml_adapters": "f68c6cee7d8d0c53b6c97dcd275d14ae8c5d9885edf250c29f0f4cc7f5d8cff6",
    "ml_contracts": "6345ce0893f6bbfd11b0b4374d527748ee079a0d08aa5607d3a4bf3ef7470490",
    "ml_delivery": "47d091674fe8423fba933b3c376aa61288ba8b4ae1bdf6f9dc19084cb6f7e507",
    "ml_framework": "bd6ce5f223b59fab1efe7534c67f900d6c2936430312905e3ff9d6573a0989a7",
    "ml_http": "b6fa93a2fa19ab958239a25a43760b3c176d676f7367e021a5d44eb694b35a2c",
}
LOCK = "97168f8fc6708348d6b92625389ab654f93e7685e36ff9c6b73825892d4e3270"


class Release(NamedTuple):
    """Keep the reviewed wheel identities together for a single rehearsal."""

    version: str
    pins: dict[str, str]
    tabular: dict[str, str] | None = None


DEVELOPMENT = Release(NEW, CANDIDATE)
BASELINE = """
import importlib, importlib.metadata as md, json, pathlib, sys
for package, version in json.loads(sys.argv[1]).items():
    module = importlib.import_module(package)
    assert pathlib.Path(module.__file__).resolve().is_relative_to(sys.prefix)
    assert md.version(package) == version
print(json.dumps({"inventory": {d.name:d.version for d in md.distributions()}}))
"""
WARNINGS = """
import warnings
from ml_framework.model_registry import get_registry
from ml_framework.forecast_models import alias_warning
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    get_registry()
assert any(w.category == DeprecationWarning and "ml_framework.algorithm_catalog" in str(w.message)
           for w in seen)
msg = alias_warning("statsforecast.autoets")
assert 'write "autoets"' in msg and "digest" in msg
assert alias_warning("autoets") is None
"""
AUDIT = """
from pathlib import Path
import sys
from ml_delivery import assessment as audit
plan, rows = audit.example()
root = Path(sys.argv[1])
digest = "eca989ae037fd44be17a0d73303b9ceb09d41d6003d2e1fe3ddbd644ec35e482"
if sys.argv[2] == "create":
    assert audit.evaluate(root, audit.freeze(root, plan), rows).digest() == digest
assert audit.inspect_result(root, digest).digest() == digest
try:
    audit.evaluate(root, audit.freeze(root, plan), rows)
except ValueError as exc:
    assert "consumed" in str(exc)
else:
    raise AssertionError("Consumed claims reused")
"""


def stage(src: Path, dest: Path, expected: str) -> None:
    """Only put verified regular files in the private installation area."""
    if src.is_symlink() or not src.is_file():
        raise ValueError("Missing or linked artifact")
    data = src.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Wrong artifact digest")
    dest.write_bytes(data)


def wheel(name: str, version: str) -> str:
    """Construct the reviewed filename without consulting a supplied manifest."""
    return f"{name}-{version}-py3-none-any.whl"


def prepare(root: Path, prior: Path, build: Path, release: Release = DEVELOPMENT) -> None:
    """Check both sets against the same candidate digests before running any installer."""
    stage(build / "constraints.txt", root / "constraints.txt", LOCK)
    for label, folder, pins, version in (
        ("prior", prior, PRIOR, OLD),
        ("direct", build / "direct", release.pins, release.version),
        ("rebuilt", build / "rebuilt", release.pins, release.version),
    ):
        if folder.is_symlink() or {p.name for p in folder.glob("*.whl")} != {
            wheel(name, version) for name in HISTORICAL_PACKAGES
        }:
            raise ValueError("Unexpected wheel set")
        (root / label).mkdir()
        for name in HISTORICAL_PACKAGES:
            file = wheel(name, version)
            stage(folder / file, root / label / file, pins[name])


def run(root: Path, *args: str | Path) -> subprocess.CompletedProcess[str]:
    """Use private scratch space and keep subprocess details out of the evidence."""
    env = dict(
        HOME=str(root),
        TMPDIR=str(root),
        PATH="/usr/bin:/bin",
        UV_CACHE_DIR=str(Path.home() / ".cache/uv"),
        UV_NO_PYTHON_DOWNLOADS="1",
    )
    try:
        result = subprocess.run(
            args,
            cwd=root,
            env=env,
            text=True,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=180,
        )
    except subprocess.TimeoutExpired:
        raise ValueError("Probe timed out") from None
    if result.returncode:
        raise ValueError(f"{Path(args[0]).name} failed ({result.returncode})")
    return result


def same(before: dict[str, str], after: dict[str, str]) -> None:
    """Require exact inventory restoration, including transitive packages."""
    if not before or before != after:
        raise ValueError("Dependency inventory differs")


def install(
    root: Path, python: Path, build: str, profile: str, release: Release = DEVELOPMENT
) -> dict[str, str]:
    """Create or upgrade one private environment and check its installed packages."""
    version = OLD if build == "prior" else release.version
    packages = {name: version for name in HISTORICAL_PROFILES[profile]}
    files = [
        str(root.parent / build / wheel(name, version))
        + ("[forecast]" if name == "ml_delivery" and profile == "forecast" else "")
        for name in packages
    ]
    uv = (shutil.which("uv") or "uv", "--offline", "--no-config")
    if not python.exists():
        run(root, *uv, "venv", "--python", sys.executable, python.parents[1])
    run(
        root,
        *uv,
        "pip",
        "install",
        "--python",
        python,
        "--no-build",
        "-c",
        root.parent / "constraints.txt",
        *files,
    )
    run(root, *uv, "pip", "check", "--python", python)
    probe = BASELINE if version == OLD else PROBE
    if build != "prior" and "ml_framework" in packages:
        probe += WARNINGS
    if profile == "forecast":
        probe += "\nimport statsforecast, mlforecast"
    report = run(root, python, "-BI", "-c", probe, json.dumps(packages))
    inventory: dict[str, str] = json.loads(report.stdout)["inventory"]
    return inventory


def check_walk(output: str) -> None:
    """Require exactly one passing test, including its error and remedy assertions."""
    if not re.search(r"Ran 1 test in [0-9.]+s\s+OK\s*\Z", output):
        raise ValueError("Missing walkthrough")


def walks(root: Path, python: Path, profile: str) -> str:
    """Measure each applicable installed walkthrough, including interpreter startup."""
    times = []
    for case in (
        "EngineExamples.test_comparison",
        "EngineExamples.test_history",
        "ProfileExample.test_cli",
    ):
        if profile == "contracts" or (profile == "engine" and case.startswith("Profile")):
            times.append("")
            continue
        start = perf_counter()
        result = run(root, python, "-BI", ROOT / "tests/test_onboarding.py", case)
        check_walk(result.stderr)
        times.append(f"{perf_counter() - start:.3f}")
    return ",".join(times)


def exercise(root: Path, build: str, profile: str, release: Release = DEVELOPMENT) -> list[str]:
    """Compare a new installation with an upgrade and restore from the saved generation."""
    clean, upgrade, restored = (
        root / name / "bin/python" for name in ("clean", "upgrade", "restore")
    )
    first = install(root, clean, build, profile, release)
    clean_times = walks(root, clean, profile)
    old = install(root, upgrade, "prior", profile)
    if "ml_delivery" in HISTORICAL_PROFILES[profile]:
        run(root, upgrade, "-BI", "-c", AUDIT, "backup", "create")
        shutil.copytree(root / "backup", root / "working")
    same(first, install(root, upgrade, build, profile, release))
    if "ml_delivery" in HISTORICAL_PROFILES[profile]:
        run(root, upgrade, "-BI", "-c", AUDIT, "working", "inspect")
    upgrade_times = walks(root, upgrade, profile)
    same(old, install(root, restored, "prior", profile))
    if "ml_delivery" in HISTORICAL_PROFILES[profile]:
        shutil.copytree(root / "backup", root / "restored")
        run(root, restored, "-BI", "-c", AUDIT, "restored", "inspect")
    return [
        f"{build},{profile},clean,{len(first)},,{clean_times}",
        f"{build},{profile},upgrade,{len(first)},{len(old)},{upgrade_times}",
    ]


def check_trial(line: str, expected: tuple[int, int, int]) -> None:
    """Keep only the scheduled trial with a complete recovery and one effect."""
    a, b, c, t, m, w, r, calls, effects = line.split(",")
    elapsed, peak, wait, restore = map(float, (t, m, w, r))
    fault = expected[2]
    if (
        tuple(map(int, (a, b, c))) != expected
        or not all(map(math.isfinite, (elapsed, peak, wait, restore)))
        or not 0 < restore < elapsed
        or peak <= 0
        or wait < 0
        or wait + restore >= elapsed
        or (fault and wait < 250)
        or bool(wait) != bool(fault)
        or int(calls) != 1 + fault
        or effects != "1"
    ):
        raise ValueError("Invalid trial")


def trials(root: Path) -> list[str]:
    """Replay the paired workload against the verified direct tabular installation."""
    examples = root / "examples"
    examples.mkdir()
    (examples / "__init__.py").touch()
    for file in ("local_workloads.py", "recovery_profile.py"):
        shutil.copyfile(ROOT / "examples" / file, examples / file)
    command = 'import runpy,sys; sys.path.insert(0,"."); runpy.run_module("examples.recovery_profile",run_name="__main__")'
    records = ["rows,pair,degraded,elapsed_ms,peak_mib,wait_ms,restore_ms,calls,receipts"]
    for pair in range(1, 21):
        for size in (1311, 8800, 17379):
            for mode in (0, 1) if pair % 2 else (1, 0):
                key = (size, pair, mode)
                try:
                    line = run(
                        root, root / "clean/bin/python", "-BI", "-c", command, *map(str, key)
                    ).stdout.strip()
                    check_trial(line, key)
                except (OSError, ValueError):
                    raise ValueError(
                        f"Recovery failed for rows={size} pair={pair} interrupted={mode}"
                    ) from None
                records.append(line)
        print("pair", pair, flush=True)
    return records


def qualify(prior: Path, build: Path, release: Release = DEVELOPMENT) -> Path:
    """Release aggregate records together only after every check succeeds."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        prepare(root, prior, build, release)
        installs = ["build,profile,path,packages,restored,comparison_s,history_s,profile_s"]
        for label in ("direct", "rebuilt"):
            for profile in PROFILES:
                print(label, profile, flush=True)
                folder = root / f"{label}-{profile}"
                folder.mkdir()
                installs.extend(exercise(folder, label, profile, release))
        recovery = trials(root / "direct-tabular")
        work = ROOT / "work"
        work.mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="candidate-", dir=work))
        pending = out / "pending"
        pending.mkdir()
        for name, rows in (("installs", installs), ("trials", recovery)):
            (pending / f"candidate-{name}.csv").write_text("\n".join(rows) + "\n")
        return pending.rename(out / "complete")


if __name__ == "__main__":
    print(qualify(Path(sys.argv[1]), Path(sys.argv[2])))
