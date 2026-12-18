"""Release checks for the independent ML distribution."""

import ast
import importlib.metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_framework_is_independent() -> None:
    """No ML library may depend on the GTM application."""
    for path in (ROOT / "packages").glob("*/src/**/*.py"):
        tree = ast.parse(path.read_bytes(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(not alias.name.startswith("gtm_") for alias in node.names), path
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("gtm_"), path
    for name in ("ml-contracts", "ml-framework", "ml-delivery", "ml-adapters", "ml-http"):
        assert not any(
            dep.lower().startswith(("gtm-", "gtm_"))
            for dep in importlib.metadata.requires(name) or []
        ), name


def test_release_unit_versions() -> None:
    """All five distribution versions must match their Python package and workspace."""
    import importlib
    import tomllib

    target = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    for project in (ROOT / "packages").glob("ml_*/pyproject.toml"):
        metadata = tomllib.loads(project.read_text())["project"]
        assert metadata["version"] == target == importlib.metadata.version(metadata["name"])
        assert importlib.import_module(project.parent.name).__version__ == target
