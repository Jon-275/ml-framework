"""Rebuild and exercise immutable wheel sets in fresh Python 3.12 environments."""

import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_PACKAGES = ("ml_contracts", "ml_framework", "ml_delivery", "ml_adapters", "ml_http")
# Callers of the original release drills import this five-package name directly.
PACKAGES = HISTORICAL_PACKAGES
HISTORICAL_PROFILES = {
    "contracts": ("ml_contracts",),
    "engine": ("ml_contracts", "ml_framework"),
    "tabular": HISTORICAL_PACKAGES,
    "forecast": HISTORICAL_PACKAGES,
}
WORKFLOW_PACKAGES = (*HISTORICAL_PACKAGES, "ml_reporting")
WORKFLOW_PROFILES = {
    "contracts": HISTORICAL_PROFILES["contracts"],
    "engine": HISTORICAL_PROFILES["engine"],
    "reporting": ("ml_contracts", "ml_reporting"),
    "tabular": WORKFLOW_PACKAGES,
    "forecast": WORKFLOW_PACKAGES,
    "notebook": WORKFLOW_PACKAGES,
    "notebook-forecast": WORKFLOW_PACKAGES,
    "tabular-requests": WORKFLOW_PACKAGES,
}

CHECKOUT_PROFILES = WORKFLOW_PROFILES
_COMMON = """
import importlib, importlib.metadata as md, importlib.util, json, pathlib, resource, sys, time
start = time.perf_counter()
expected = json.loads(sys.argv[1])
for package, version in expected.items():
    module = importlib.import_module(package)
    assert pathlib.Path(module.__file__).resolve().is_relative_to(sys.prefix), package
    assert md.version(package) == module.__version__ == version
if set(expected) == {"ml_contracts", "ml_reporting"}:
    from ml_reporting import ModelIO
    for name in ("ml_delivery", "ml_adapters", "ml_framework", "ml_http", "sklearn", "numpy", "pandas", "duckdb"):
        assert importlib.util.find_spec(name) is None, name
if len(expected) == 1:
    assert importlib.util.find_spec("sklearn") is None
    assert importlib.util.find_spec("numpy") is None
if "ml_framework" in expected:
    from ml_framework.assessment import compare, example, inspect_report
    plan, rows = example()
    digest = "eca989ae037fd44be17a0d73303b9ceb09d41d6003d2e1fe3ddbd644ec35e482"
    result = compare(plan, rows)
    assert result.digest() == digest
    assert inspect_report(plan, rows[::-1], digest) == result
    try:
        inspect_report(plan, rows, "0" * 64)
    except ValueError as exc:
        assert "digest mismatch" in str(exc)
    else:
        raise AssertionError("Accepted a different assessment")
if "ml_delivery" in expected:
    import tempfile
    from contextlib import closing
    from ml_delivery import assessment as audit
    from ml_contracts.sqlite import connect_sqlite
    assert audit.compare is compare
    with tempfile.TemporaryDirectory() as directory:
        workspace = pathlib.Path(directory)
        assert audit.evaluate(workspace, audit.freeze(workspace, plan), rows) == result
        assert audit.inspect_result(workspace, digest) == result
        with closing(connect_sqlite(workspace / "assessments/audit.sqlite")) as db, db:
            db.execute("DELETE FROM claims WHERE member=(SELECT min(member) FROM claims)")
        try:
            audit.inspect_result(workspace, digest)
        except ValueError as exc:
            assert "no matching audit seal" in str(exc)
        else:
            raise AssertionError("Accepted an incomplete seal")
if set(expected) == {"ml_contracts", "ml_framework"}:
    assert "ml_contracts.sqlite" not in sys.modules
    assert "pandas" not in sys.modules
    for name in ("ml_delivery", "ml_adapters", "ml_http", "sklearn", "duckdb"):
        assert importlib.util.find_spec(name) is None, name
"""
_INVENTORY = """
inventory = {d.name: d.version for d in md.distributions()}
assert not any(k.lower().startswith(("gtm-", "gtm_")) for k in inventory)
# The recovery drill separately checks each historical inventory against its signed manifest.
if set(expected.values()) not in ({"1.4.0"}, {"1.5.0"}, {"1.5.1"}):
    assert not {"lightgbm","catboost","prophet","pillow"} & {name.lower() for name in inventory}
print(json.dumps(dict(inventory=inventory, seconds=time.perf_counter()-start,
    peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024))))
"""


PROBE = _COMMON + _INVENTORY
_WORKFLOW_CHECKS = """
if "ml_delivery" in expected:
    from ml_delivery import Workflow
    from ml_delivery.skill_distribution import VERSION, _catalog
    from ml_delivery.job_providers import reviewed_inventory
    from ml_adapters.snapshots import ApprovedBatchSource
    from ml_framework.diagnostics import tail_rate
    from ml_reporting.text import render_text
    assert len(_catalog()[VERSION]) == 18
    assert not reviewed_inventory(())
    assert tail_rate((1.0,2.0),1.5).above == 1
    assert callable(render_text) and callable(ApprovedBatchSource)
    assert Workflow.draft(template="renewal", workspace="dry").preview().config_id
    assert not pathlib.Path("dry").exists()
    fixture=pathlib.Path(sys.argv[2])
    from ml_delivery.workflow_spec import resolve
    profile=resolve(fixture.read_bytes())
    if importlib.util.find_spec("statsforecast") is None:
        assert profile.readiness == "missing", profile.readiness
    else:
        assert profile.readiness == "ready", profile.readiness
        from ml_framework.forecast_models import TrailingMean
        assert callable(TrailingMean)
"""


def profile_probe(packages: dict[str, str]) -> tuple[str | Path, ...]:
    """Pair the installed generation with only the checks and inputs it supports."""
    expected = json.dumps(packages)
    if "ml_delivery" in packages and "ml_reporting" in packages:
        return (
            _COMMON + _WORKFLOW_CHECKS + _INVENTORY,
            expected,
            ROOT / "tests/fixtures/workflow/forecast.yaml",
        )
    return PROBE, expected


def run(*args: str | Path, cwd: Path = ROOT, expected: int = 0) -> str:
    """Run without inherited Python paths or a workspace virtual environment."""
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "VIRTUAL_ENV"}}
    result = subprocess.run(args, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE)
    if result.returncode != expected:
        raise RuntimeError(f"{args[0]} returned {result.returncode}, expected {expected}")
    return result.stdout


def wheel_extra(package: str, profile: str) -> str:
    """Select every requested extra on the wheel providing that extra."""
    if package == "ml_adapters" and profile == "tabular-requests":
        return "[requests]"
    if package == "ml_delivery" and profile in {"forecast", "notebook", "notebook-forecast"}:
        return "[" + profile.replace("-", ",") + "]"
    return ""


def profiles(folder: Path) -> dict[str, tuple[str, ...]]:
    """Check project membership, common version and distribution names before building."""
    found = {p.parent.name: p for p in folder.glob("*/pyproject.toml")}
    if set(found) != set(WORKFLOW_PACKAGES):
        raise ValueError("unexpected package membership")
    versions = set()
    for package, manifest in found.items():
        project = tomllib.loads(manifest.read_text())["project"]
        if project["name"].replace("-", "_") != package:
            raise ValueError("package name changed")
        versions.add(project["version"])
    if len(versions) != 1:
        raise ValueError("mixed project versions")
    return WORKFLOW_PROFILES.copy()


def verify_notices(path: Path, stem: str) -> None:
    """Check the actual contents without extracting untrusted paths."""
    for filename in ("LICENSE", "NOTICE"):
        message = f"{path.name}: missing or altered {filename}"
        try:
            if path.suffix == ".whl":
                with ZipFile(path) as wheel:
                    data = wheel.read(f"{stem}.dist-info/licenses/{filename}")
            else:
                with tarfile.open(path, "r:gz") as source:
                    member = source.getmember(f"{stem}/{filename}")
                    if not member.isfile():
                        raise ValueError(message)
                    stream = source.extractfile(member)
                    if stream is None:
                        raise ValueError(message)
                    data = stream.read()
        except KeyError as error:
            raise ValueError(message) from error
        if data != (ROOT / filename).read_bytes():
            raise ValueError(message)


def verify(folder: Path) -> None:
    """Exercise direct and rebuilt wheels without resolving ML packages from an index."""
    checked = profiles(ROOT / "packages")
    direct, rebuilt = folder / "direct", folder / "rebuilt"
    versions = {
        name: tomllib.loads((ROOT / "packages" / name / "pyproject.toml").read_text())["project"][
            "version"
        ]
        for name in CHECKOUT_PROFILES["tabular"]
    }
    constraints = folder / "constraints.txt"
    constraints.write_text(
        run("uv", "export", "--locked", "--no-hashes", "--no-dev", "--no-emit-workspace")
    )
    for kind in ("--sdist", "--wheel"):
        run("uv", "build", "--all-packages", kind, "--no-build-isolation", "-o", direct)
    for name, version in versions.items():
        archive = direct / f"{name}-{version}.tar.gz"
        run("uv", "build", archive, "--wheel", "--no-build-isolation", "-o", rebuilt)
        stem = f"{name}-{version}"
        verify_notices(archive, stem)
        for build in (direct, rebuilt):
            verify_notices(build / f"{stem}-py3-none-any.whl", stem)
    summary: dict[str, object] = {
        "python": sys.version,
        "revision": run("git", "rev-parse", "HEAD").strip(),
    }
    for build in (direct, rebuilt):
        expected = {f"{name}-{version}-py3-none-any.whl" for name, version in versions.items()}
        if {p.name for p in build.glob("*.whl")} != expected:
            raise ValueError("Release wheel set does not match declared packages and versions")
        summary[build.name] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in build.glob("*")
            if p.is_file() and not p.name.startswith(".")
        }
        for filename in expected:
            if (direct / filename).read_bytes() != (build / filename).read_bytes():
                raise ValueError("Rebuilt wheel differs")
        for profile, members in checked.items():
            venv = folder / f"{build.name}-{profile}"
            run("uv", "venv", "--python", sys.executable, venv, cwd=folder)
            binary = venv / "bin"
            packages = {name: versions[name] for name in members}
            wheels = [
                str(build / f"{name}-{version}-py3-none-any.whl") + wheel_extra(name, profile)
                for name, version in packages.items()
            ]
            run(
                "uv",
                "pip",
                "install",
                "--python",
                binary / "python",
                "-c",
                constraints,
                *wheels,
                cwd=folder,
            )
            run("uv", "pip", "check", "--python", binary / "python", cwd=folder)
            record = json.loads(
                run(
                    binary / "python",
                    "-I",
                    "-c",
                    *profile_probe(packages),
                    cwd=folder,
                )
            )
            installed = {name.lower().replace("_", "-") for name in record["inventory"]}
            if (
                "notebook" in profile
                and not {"notebook", "ipykernel", "nbformat", "nbclient"} <= installed
            ):
                raise ValueError("Missing notebook dependencies")
            if "forecast" in profile and not {"statsforecast", "mlforecast"} <= installed:
                raise ValueError("Missing forecast dependencies")
            if profile.startswith("tabular") and ("requests" in installed) != (
                "requests" in profile
            ):
                raise ValueError("Unexpected requests dependencies")
            record["local_wheel_bytes"] = sum(
                p.stat().st_size for p in build.glob("*.whl") if p.name.split("-")[0] in packages
            )
            summary[venv.name] = record
            run(binary / "ml-contracts", "schema", "model", cwd=folder)
            invalid = folder / "invalid.json"
            invalid.write_text("{}")
            run(binary / "ml-contracts", "validate", "model", invalid, cwd=folder, expected=1)
            if "ml_delivery" in packages:
                run(binary / "ml-delivery", "--help", cwd=folder)
            if profile == "forecast":
                run(
                    binary / "ml-delivery",
                    "--workspace",
                    venv / "demo",
                    "demo",
                    "--algorithm",
                    "logistic-regression",
                    "--run-id",
                    "installed",
                    cwd=folder,
                )
        location = folder / f"{build.name}-race"
        location.mkdir(mode=0o700)
        run(
            sys.executable,
            "-I",
            ROOT / "scripts/check_reporting.py",
            location,
            folder / f"{build.name}-tabular/bin/python",
            folder / f"{build.name}-reporting/bin/python",
        )
        summary[build.name + "-report-recovery"] = "matched"
    (folder / "inspection.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(folder / "inspection.json")


if __name__ == "__main__":
    (ROOT / "work").mkdir(exist_ok=True)
    verify(Path(tempfile.mkdtemp(prefix="install-", dir=ROOT / "work")))
