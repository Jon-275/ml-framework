"""Protect the current reader journey independently of archived engineering records."""

import csv
import hashlib
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs"
RECORDS = ROOT / "engineering/roadmap"


def historical_reference(text: str) -> bool:
    """Flag archived material and retired versions in links, prose or shell commands."""
    if re.search(r"(?i)roadmap|changelog|engineering/|\b(?:previous|prior|older) release", text):
        return True
    versions = re.findall(r"(?i)\bv?(\d+\.\d+\.\d+)\b", text)
    return any(version != "1.4.0" for version in versions)


@pytest.mark.parametrize(
    "extra",
    [
        "gh release download v1.3.0 -R Jon-275/ml-framework",
        "[files](https://github.com/Jon-275/ml-framework/releases/download/v1.3.0/SHA256SUMS)",
        "[history](../engineering/README.md)",
    ],
)
def test_historical_references_are_rejected(extra: str) -> None:
    """A working current download must not conceal an additional obsolete route."""
    assert historical_reference((GUIDE / "install.md").read_text() + "\n" + extra)


def test_reader_journey() -> None:
    """Reach every guide from the index without sending a reader into project history."""
    pages = {ROOT / "README.md", *GUIDE.rglob("*.md")}
    pending = [ROOT / "README.md"]
    visited: set[Path] = set()
    while pending:
        page = pending.pop()
        if page in visited:
            continue
        visited.add(page)
        text = page.read_text()
        assert not historical_reference(text), page
        for link in re.findall(r"\]\(([^)]+)\)", text):
            if "://" in link:
                continue
            name, _, anchor = link.partition("#")
            dest = (page.parent / name).resolve() if name else page
            assert dest.is_relative_to(ROOT) and dest.exists(), (page, link)
            if dest in pages:
                pending.append(dest)
            if anchor:
                headings = re.findall(r"^#{1,6} (.+)$", dest.read_text(), re.M)
                assert anchor in {
                    re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings
                }, link
    assert visited == pages
    assert GUIDE / "README.md" in visited


def test_current_installation_is_bound_to_the_checked_files() -> None:
    """Verify all ten filenames and require the independent pin before installation."""
    text = (GUIDE / "install.md").read_text()
    manifest = json.loads((RECORDS / "releases/1.4.0.json").read_bytes())
    direct = {
        k.split("/")[1]: v for k, v in manifest["artifacts"].items() if k.startswith("direct/")
    }
    assert len(direct) == 10
    checks = "".join(f"{direct[f]}  {f}\n" for f in sorted(direct))
    pin = hashlib.sha256(checks.encode()).hexdigest()
    wheels = sorted(f for f in direct if f.endswith(".whl"))
    assert len(wheels) == 5 and sorted(re.findall(r"\./([\w.-]+\.whl)", text)) == wheels
    steps = [
        "gh release download v1.4.0",
        pin,
        "shasum -a 256 -c -",
        "shasum -a 256 -c SHA256SUMS",
        "uv pip install",
        "uv pip check",
        " demo ",
        " status ",
    ]
    positions = [text.index(step) for step in steps]
    assert positions == sorted(positions)


def test_evidence_locations() -> None:
    """Resolve the historical evidence identifiers without rewriting the registers."""
    for register in [RECORDS, RECORDS / "enhancements", RECORDS / "next-generation"]:
        with (register / "tasks.csv").open() as stream:
            for row in csv.DictReader(stream):
                _, _, proof = row["evidence"].partition("@")
                if proof.startswith("docs/"):
                    assert (ROOT / "engineering" / proof.removeprefix("docs/")).is_file(), proof
