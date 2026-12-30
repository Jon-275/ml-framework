"""Protect the license and attribution in each distribution."""

import tomllib
from pathlib import Path
from zipfile import ZipFile

import pytest
from scripts.verify_install import ROOT, WORKFLOW_PACKAGES, verify_notices


@pytest.mark.parametrize("package", WORKFLOW_PACKAGES)
def test_package_notices(package: str) -> None:
    """Every package must ship the same two documents."""
    folder = ROOT / "packages" / package
    project = tomllib.loads((folder / "pyproject.toml").read_text())["project"]
    assert project["license"] == "Apache-2.0"
    assert project["license-files"] == ["LICENSE", "NOTICE"]
    for filename in project["license-files"]:
        assert (folder / filename).read_bytes() == (ROOT / filename).read_bytes()


@pytest.mark.parametrize("notice", [None, b"wrong"])
def test_incomplete_wheel(tmp_path: Path, notice: bytes | None) -> None:
    """Reject omissions and substitutions even when the license is present."""
    path = tmp_path / "sample.whl"
    prefix = "sample-1.dist-info/licenses/"
    with ZipFile(path, "w") as archive:
        archive.write(ROOT / "LICENSE", prefix + "LICENSE")
        if notice is not None:
            archive.writestr(prefix + "NOTICE", notice)
    with pytest.raises(ValueError, match="NOTICE"):
        verify_notices(path, "sample-1")


def test_incomplete_source(tmp_path: Path) -> None:
    """Missing attribution must also fail on the source distribution."""
    import tarfile

    path = tmp_path / "sample.tar.gz"
    with tarfile.open(path, "w:gz") as source:
        source.add(ROOT / "LICENSE", arcname="sample-1/LICENSE")
    with pytest.raises(ValueError, match="NOTICE"):
        verify_notices(path, "sample-1")


def test_adapter_dependency_floor() -> None:
    """Require a patched Arrow decoder even on a standalone wheel install."""
    from packaging.requirements import Requirement

    manifest = ROOT / "packages/ml_adapters/pyproject.toml"
    deps = tomllib.loads(manifest.read_text())["project"]["dependencies"]
    (arrow,) = [Requirement(dep) for dep in deps if dep.startswith("pyarrow")]
    assert "26.0.0" not in arrow.specifier and "23.0.1" not in arrow.specifier
    assert "26.0.1" in arrow.specifier


def test_release_uses_template_provider() -> None:
    """A standalone install must support the renewal design bundled in delivery."""
    import json
    from importlib.metadata import requires

    template = ROOT / "packages/ml_delivery/src/ml_delivery/renewal.json"
    model = json.loads(template.read_bytes())["model"]
    assert f"{model['library']}=={model['implementation']}" in (requires("ml-delivery") or ())
