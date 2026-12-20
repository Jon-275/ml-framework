"""Install a reviewed test wheel in a temporary environment and exercise real journal reuse."""

import json
import os
import shutil
import subprocess
import sys
import sysconfig
import venv
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parent / "fixtures/estimator_wheel"


def test_qualification_across_installs_and_restarts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prove isolated installation, fresh readback and both independent binding changes."""
    uv = shutil.which("uv")
    assert uv is not None
    monkeypatch.setenv("ML_PARENT_SENTINEL", "private")
    env = {
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "PATH": os.defpath,
        "UV_PYTHON_DOWNLOADS": "never",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    def run(cwd: Path, *args: str | Path) -> str:
        """Capture output privately and identify the failed build or replay."""
        child = subprocess.run(args, cwd=cwd, env=env, text=True, capture_output=True, timeout=60)
        if child.returncode:
            stage = args[-1] if cwd == workspace else cwd.name
            raise AssertionError(f"Wheel check failed at {stage} with exit {child.returncode}")
        return child.stdout

    def install(
        case: str,
        version: str = "1.0",
        literal: int = 0,
        setting: int = 0,
        sibling: int = 0,
        default: int = 5,
    ) -> Path:
        """Build only the local estimator and share the locked framework dependencies."""
        project = tmp_path / case
        project.mkdir()
        build = (FIXTURE / "pyproject.toml").read_text()
        (project / "pyproject.toml").write_text(
            build.replace('version = "1.0"', f'version = "{version}"')
        )
        code = (FIXTURE / "trial_estimator.py").read_text()
        code = code.replace("SHIFT = 0.0", f"SHIFT = {setting}.0")
        assert code.count("offset: float = 5.0") == 1
        code = code.replace("offset: float = 5.0", f"offset: float = {default}.0")
        helper = (FIXTURE / "trial_settings.py").read_text()
        (project / "trial_settings.py").write_text(
            helper.replace("SHIFT = 0.0", f"SHIFT = {sibling}.0")
        )
        assert code.count("+ 0.0") == 1
        (project / "trial_estimator.py").write_text(code.replace("+ 0.0", f"+ {literal}.0"))
        run(project, sys.executable, "-IB", "-m", "hatchling", "build", "-t", "wheel")
        wheel = project / "dist" / f"trial_estimator-{version}-py3-none-any.whl"
        assert wheel.is_file()
        venv.EnvBuilder().create(project / "env")
        python = project / "env/bin/python"
        run(
            project,
            uv,
            "--no-config",
            "--offline",
            "--no-cache",
            "pip",
            "install",
            "--python",
            python,
            "--no-index",
            "--no-deps",
            wheel,
        )
        packages = FIXTURE.parents[2] / "packages"
        roots = [sysconfig.get_path("purelib"), *(str(path) for path in packages.glob("ml_*/src"))]
        purelib = project / "env/lib/python3.12/site-packages"
        (purelib / "locked.pth").write_text("\n".join(roots) + "\n")
        return python

    def probe(python: Path, mode: str) -> dict[str, str]:
        """Start a fresh interpreter so no registry or module state carries over."""
        result = run(workspace, python, "-IB", FIXTURE / "probe.py", mode)
        parsed = json.loads(result)
        assert isinstance(parsed, dict)
        return parsed

    original = install("original")
    baseline = probe(original, "fit")
    assert probe(install("reinstalled"), "replay") == baseline
    changed = probe(original, "config")
    assert baseline["runtime"] == changed["runtime"]
    assert baseline["model"] != changed["model"]
    assert baseline["class"] == changed["class"]
    revised = probe(install("revised", literal=2), "runtime")
    module = probe(install("module", setting=1), "module")
    helper = probe(install("helper", sibling=3), "helper")
    variants = baseline, revised, module, helper
    for key in ("runtime", "class"):
        assert len({r[key] for r in variants}) == 4
    assert len({r["model"] for r in variants}) == 1
    assert len({r["predictions"] for r in (*variants, changed)}) == 5
    assert len({r["panel"] for r in (*variants, changed)}) == 1
    assert probe(install("incompatible", version="2.0"), "incompatible") == {"version": "refused"}
    default_change = probe(install("changed-default", default=23), "default")
    assert default_change["class"] != baseline["class"]
    assert default_change["runtime"] != baseline["runtime"]
    assert default_change["predictions"] == baseline["predictions"]
    assert probe(original, "replay") == baseline

    # This is a disposable provider wheel. Keep the original environment intact.
    removed = install("removed")
    run(
        workspace,
        uv,
        "--no-config",
        "--offline",
        "pip",
        "uninstall",
        "--python",
        removed,
        "trial-estimator",
    )
    missing = run(
        workspace,
        removed,
        "-IB",
        "-c",
        """from ml_framework.estimator_providers import Provider,register_provider
try:
    register_provider(Provider("trial-shift","regression","trial-estimator","1.0","trial_estimator:Shift"))
except ValueError as error:
    print(error)
else:
    raise AssertionError("missing provider was accepted")
""",
    )
    assert "missing or changed" in missing and "Inspect the environment" in missing
    assert probe(original, "replay") == baseline
