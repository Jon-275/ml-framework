"""Keep checkout installs distinct from the historical signed distribution."""

from pathlib import Path

import pytest
from scripts import verify_install as installer


def test_install(tmp_path: Path) -> None:
    """Preserve the six-package boundary even if an extra project or source appears."""
    from scripts.verify_install import profiles

    packages = set(installer.WORKFLOW_PACKAGES)
    actual = profiles(installer.ROOT / "packages")
    assert len(packages) == 6 and len(actual) == 8
    assert set(actual["reporting"]) == {"ml_contracts", "ml_reporting"}
    assert set(actual["notebook-forecast"]) == packages
    assert "ml_reporting" not in installer.PACKAGES
    with pytest.raises(ValueError):
        profiles(tmp_path)
    for name in packages:
        (tmp_path / name).mkdir()
        (tmp_path / name / "pyproject.toml").write_bytes(
            (installer.ROOT / "packages" / name / "pyproject.toml").read_bytes()
        )
    assert profiles(tmp_path) == actual
    alien = tmp_path / "additional"
    alien.mkdir()
    (alien / "pyproject.toml").write_text('[project]\nname="additional"\n')
    with pytest.raises(ValueError):
        profiles(tmp_path)
