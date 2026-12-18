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
