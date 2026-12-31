"""Protect the current reader journey and contributor references."""

import hashlib
import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs"
ENGINEERING = ROOT / "engineering"
VERSION = "1.5.2"
TAG = "v1.5.2"
CHECKOUT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]


def historical_reference(text: str) -> bool:
    """Detect project history without confusing an assessment plan with a roadmap."""
    if re.search(
        r"(?i)roadmap|changelog|implementation[- ](?:plan|backlog)|release (?:notes|history)|"
        r"\b(?:previous|prior|older|retired|earlier) (?:release|version)s?\b",
        text,
    ):
        return True
    # Match complete tags before short version labels so a prerelease cannot
    # be mistaken for the current major and minor version.
    tags = re.findall(
        r"(?i)\bv?(\d+\.\d+\.\d+(?:[.-]?(?:alpha|beta|rc|dev|post|a|b)\.?\d+)?)",
        text,
    )
    labels = re.findall(r"(?i)\b(?:v|(?:ml framework|release|version)\s+)(\d+\.\d+)\b", text)
    return any(tag != VERSION for tag in tags) or any(
        label != VERSION.rsplit(".", 1)[0] for label in labels
    )


def check_page(page: Path, root: Path) -> set[Path]:
    """Check destinations on each page, even if the page has no incoming links."""
    assert page.resolve().is_relative_to(root), page
    text = page.read_text()
    if page != ROOT / "CHANGELOG.md":
        assert not historical_reference(page.name + "\n" + text.replace("](CHANGELOG.md)", "]")), (
            page
        )
    if page.is_relative_to(GUIDE) or page == ROOT / "README.md":
        assert "engineering/" not in text
    targets = set()
    for link in re.findall(r"\]\(([^)]+)\)|^\[[^\]]+\]:\s*(\S+)", text, re.M):
        url = link[0] or link[1]
        if "://" in url:
            continue
        name, _, anchor = url.partition("#")
        dest = (page.parent / name).resolve() if name else page
        assert dest.is_relative_to(root) and dest.exists(), (page, url)
        targets.add(dest)
        if anchor:
            headings = re.findall(r"^#{1,6} (.+)$", dest.read_text(), re.M)
            assert anchor in {
                re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings
            }, url
    return targets


@pytest.mark.parametrize(
    "extra",
    [
        "gh release download v1.4.0 -R Jon-275/ml-framework",
        "gh release download v1.5.0.dev1 -R Jon-275/ml-framework",
        "gh release download v1.3.0 -R Jon-275/ml-framework",
        "[files](https://github.com/Jon-275/ml-framework/releases/download/v1.3.0/SHA256SUMS)",
        "# Implementation plan",
        "Prior versions",
        "# 1.3.0\nThis release added recovery checks.",
        "ml-framework==1.2.0",
        "gh release download v1.4.0rc1 -R Jon-275/ml-framework",
        "https://github.com/Jon-275/ml-framework/releases/tag/v1.4.0-rc.1",
        "ML Framework v1.2",
        "Release 1.3",
        "[broken](#missing)",
        "[missing]: stable.md",
        "[escape](../)",
    ],
)
def test_invalid_documentation_is_rejected(tmp_path: Path, extra: str) -> None:
    """Adding an unsupported route to a valid page must fail."""
    page = tmp_path / "example.md"
    page.write_text("# Example\n[Link](#example)\n")
    check_page(page, tmp_path)
    page.write_text(page.read_text() + extra)
    with pytest.raises(AssertionError):
        check_page(page, tmp_path)


def test_link_cannot_escape_through_symlink(tmp_path: Path) -> None:
    """Keep documentation checks inside the checkout."""
    root = tmp_path / "project"
    root.mkdir()
    page = root / "page.md"
    page.write_text("[local](shortcut)")
    (root / "shortcut").symlink_to(tmp_path)
    with pytest.raises(AssertionError):
        check_page(page, root)


def test_current_documentation() -> None:
    """Check user and contributor pages independently, including unlinked files."""
    pages = set(ROOT.glob("*.md"))
    for directory in ("docs", "engineering", "packages", "examples", "models", "scripts", "tests"):
        pages.update((ROOT / directory).rglob("*.md"))
    links = {page: check_page(page, ROOT) for page in pages}
    for index, folder in [(ROOT / "README.md", GUIDE), (ENGINEERING / "README.md", ENGINEERING)]:
        section = {index, *folder.rglob("*.md")}
        pending = [index]
        visited: set[Path] = set()
        while pending:
            page = pending.pop()
            if page in visited:
                continue
            visited.add(page)
            if folder == GUIDE:
                assert all(not dest.is_relative_to(ENGINEERING) for dest in links[page])
            pending.extend(links[page] & section)
        assert visited == section
    assert GUIDE / "README.md" in links[ROOT / "README.md"]
    assert ENGINEERING / "README.md" in links[ROOT / "AGENTS.md"]


def test_current_installation_is_bound_to_the_checked_files() -> None:
    """Bind the installation commands to every published wheel and source archive."""
    text = (GUIDE / "install.md").read_text()
    assert CHECKOUT == VERSION and TAG == "v" + VERSION
    assert f"git clone --branch {TAG} --depth 1 https://github.com/Jon-275/ml-framework.git" in text
    assert "gh release download" not in text
    packages = (
        "ml_adapters",
        "ml_contracts",
        "ml_delivery",
        "ml_framework",
        "ml_http",
        "ml_reporting",
    )
    names = sorted(
        f"{package}-{VERSION}{suffix}"
        for package in packages
        for suffix in ("-py3-none-any.whl", ".tar.gz")
    )
    checks = (ENGINEERING / "workflow-sha256.txt").read_bytes()
    lines = checks.decode().splitlines()
    assert len(lines) == len(names)
    for line, name in zip(lines, names, strict=True):
        assert re.fullmatch(r"[a-f0-9]{64}  " + re.escape(name), line)
    pin = hashlib.sha256(checks).hexdigest()
    assert "modular workflow" in text.lower() and "source checkout" in text.lower()
    wheels = [f for f in names if f.endswith(".whl")]
    assert sorted(re.findall(r"\./([\w.-]+\.whl)", text)) == wheels
    steps = [
        f"https://github.com/Jon-275/ml-framework/releases/download/{TAG}",
        'curl -fsSL "$base/SHA256SUMS"',
        pin,
        "shasum -a 256 -c -",
        'curl -fsSL "$base/$file"',
        "shasum -a 256 -c SHA256SUMS",
        "uv pip install",
        "uv pip check",
        " demo ",
        " status ",
    ]
    positions = [text.index(step) for step in steps]
    assert positions == sorted(positions)


def test_installation_entry_point() -> None:
    """Keep one installation route with the current package version and release URL."""
    title = f"Install and verify ML Framework {VERSION}"
    readme = (ROOT / "README.md").read_text()
    assert re.findall(r"\[(Install and verify ML Framework [^\]]+)\]\(([^)]+)\)", readme) == [
        (title, "docs/install.md")
    ]
    install = (GUIDE / "install.md").read_text()
    assert install.splitlines()[0] == f"# {title}"
    assert f"https://github.com/Jon-275/ml-framework/releases/tag/{TAG}" in install


def test_guide_navigation() -> None:
    skill = ROOT / ".agents/skills/repo-clarity/SKILL.md"
    guides = [ROOT / name for name in ("engineering/README.md", "AGENTS.md")]
    for page in guides:
        text = re.sub(
            r"<!-- devloop:begin .*?<!-- devloop:end .*?-->", "", page.read_text(), flags=re.S
        )
        local = {
            (page.parent / link).resolve()
            for link in re.findall(r"\]\(([^)#]+)", text)
            if "://" not in link
        }
        assert skill in local, page
        for path in local:
            assert path.exists(), path
    name = skill.parent.name
    assert f"name: {name}" in skill.read_text().split("---", 2)[1].splitlines()
    assert f"${name}" in (skill.parent / "agents/openai.yaml").read_text()
    guide = (ROOT / "engineering/README.md").read_text()
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    for folder in config["tool"]["pytest"]["ini_options"]["testpaths"]:
        assert f"(../{folder}/)" in guide
    for package in (ROOT / "packages").glob("ml_*"):
        assert f"packages/{package.name}/src/{package.name}/" in guide


def test_workflow_reader_examples() -> None:
    """Keep the documented settings consistent with the renewal example."""
    import json

    import yaml

    design = json.loads((ROOT / "tests/fixtures/workflow/renewal.json").read_bytes())
    guide = (GUIDE / "design.md").read_text()
    (block,) = re.findall(r"^```yaml\n(.*?)^```$", guide, re.MULTILINE | re.DOTALL)
    settings = yaml.safe_load(block)
    assert settings == {"tuning": design["tuning"], "split": design["split"]}
    assert (GUIDE / "reports.md").is_file()
    assert (GUIDE / "skills.md").is_file()


def test_public_use_limits() -> None:
    """Expose the trust boundary and known advisories to first-time users."""
    scope = (ROOT / "README.md").read_text().split("## Scope and support\n", 1)[1]
    text = " ".join(scope.split())
    assert "one trusted operator and one writer" in text
    readme = (ROOT / "README.md").read_text()
    guide = (GUIDE / "install.md").read_text()
    assert "(SECURITY.md#dependency-advisories)" in readme.split("## Try a renewal model")[0]
    assert "(../SECURITY.md#dependency-advisories)" in guide.split("## Run the examples")[0]
    assert "does not establish production readiness" in text
    assert "AI client compatibility" in text


def test_publication_and_enterprise_qualification() -> None:
    """Keep publication checks separate from the independent deployment decision."""
    guide = (ENGINEERING / "README.md").read_text()
    public, heading, rest = guide.partition("## Enterprise qualification\n")
    assert heading and "Keep an incomplete candidate private" not in guide
    scope = " ".join(public.split("## Open-source publication\n", 1)[1].split())
    assert "owner approval" in scope and "both installation paths" in scope
    assert "checksums" in scope and "local paths" in scope
    assert "Verify the public download and installation after publication" in scope
    evidence = " ".join(rest.split("\n## ", 1)[0].split())
    assert "Before recommending a deployment" in evidence
    assert "matched resource measurements" in evidence and "downstream checks" in evidence
    assert "Independent review" in evidence and "independent restore" in evidence
    assert "check_workflow_release.py" in evidence and "observed host evidence" in evidence
    assert "keeps the recommendation on hold" in evidence
    assert "no authority to distribute software" in evidence
