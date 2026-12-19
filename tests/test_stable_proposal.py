"""Check the proposed release unit independently of historical candidate receipts."""

import importlib.metadata as md
import tomllib
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).parents[1]
DEPS = {
    "ml-contracts": [],
    "ml-http": [],
    "ml-framework": ["ml-contracts"],
    "ml-adapters": ["ml-contracts", "ml-framework", 'ml-http; extra == "requests"'],
    "ml-delivery": [
        "ml-contracts",
        "ml-framework[tabular]",
        "ml-adapters[tabular]",
        "ml-http",
        'ml-framework[forecast]; extra == "forecast"',
    ],
}


def test_release_graph() -> None:
    """An optional extra must not select a different internal generation."""
    assert tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"] == "1.0.0"
    lock = tomllib.loads((ROOT / "uv.lock").read_text())["package"]
    assert {p["name"]: p["version"] for p in lock if p["name"] in DEPS} == dict.fromkeys(
        DEPS, "1.0.0"
    )
    for package, expected in DEPS.items():
        assert md.version(package) == "1.0.0"
        deps = [Requirement(line) for line in md.requires(package) or ()]
        internal = [d for d in deps if d.name.startswith("ml-")]
        assert len(internal) == len(expected)
        assert set(internal) == {
            Requirement(line.replace(";", "==1.0.0;") if ";" in line else line + "==1.0.0")
            for line in expected
        }
        for dep in internal:
            for other in ("0.1.1", "0.2.0.dev0", "1.0.0rc1", "1.0.1", "1.1.0"):
                assert not dep.specifier.contains(other, prereleases=True)
