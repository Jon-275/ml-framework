"""Refuse ambiguous inventory, altered source archives and stale release manifests."""

import json
from pathlib import Path

import pytest
from scripts import check_enhancement as check
from scripts.verify_install import HISTORICAL_PACKAGES, WORKFLOW_PACKAGES


def test_exact_constraints() -> None:
    assert check.pins("pandas==3.0.6\n# note\nML_A==1.1.0rc1") == {
        "pandas": "3.0.6",
        "ml-a": "1.1.0rc1",
    }
    for line in (
        "pandas>=2",
        "pandas==3.*",
        "pandas",
        "pandas==3\nPandas==4",
        "foo @ https://example.invalid",
    ):
        with pytest.raises(ValueError):
            check.pins(line)


@pytest.mark.parametrize("other", ["1.0.0", "1.1.0rc1"])
@pytest.mark.parametrize(
    ("version", "packages", "count"),
    [("1.4.0", HISTORICAL_PACKAGES, 15), ("1.5.0.dev1", WORKFLOW_PACKAGES, 18)],
)
def test_qualified_file_set(
    tmp_path: Path, other: str, version: str, packages: tuple[str, ...], count: int
) -> None:
    """Keep the historical and development artifact sets separate."""

    def inspect() -> dict[str, str]:
        return check.artifacts(tmp_path, version, packages=packages)

    for directory in ("direct", "rebuilt"):
        folder = tmp_path / directory
        folder.mkdir()
        for file in check.files(directory, version, packages=packages):
            (folder / file).write_text(file)
    baseline = inspect()
    assert len(baseline) == count
    manifest = tmp_path / "candidate.json"
    manifest.write_text(json.dumps(baseline))
    key = check.digest(manifest)
    check.match(manifest, key, baseline)
    with pytest.raises(ValueError):
        check.match(manifest, "0" * 64, baseline)
    archive = next((tmp_path / "direct").glob("*.tar.gz"))
    archive.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        check.match(manifest, key, inspect())
    wheel = next((tmp_path / "rebuilt").glob("*.whl"))
    wheel.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        inspect()
    wheel.write_text(wheel.name)
    wheel.rename(wheel.with_name(wheel.name.replace(version, other)))
    with pytest.raises(ValueError):
        inspect()


def test_profile_conflicts(tmp_path: Path) -> None:
    for index in range(2):
        folder = tmp_path / f"pandas-{index}.dist-info"
        folder.mkdir()
        (folder / "METADATA").write_text(f"Name: pandas\nVersion: {index}\n")
        if not index:
            assert check.installed(tmp_path) == {"pandas": "0"}
    with pytest.raises(ValueError):
        check.installed(tmp_path)


@pytest.mark.parametrize("duplicate", ["Version: 2", "Name: other", "Version: 1", "Name: example"])
def test_multiple_headers_withhold_inventory(tmp_path: Path, duplicate: str) -> None:
    """Conflicting or repeated headers cannot pass as one exact installed pin."""
    folder = tmp_path / "example-1.dist-info"
    folder.mkdir()
    (folder / "METADATA").write_text(f"Name: example\nVersion: 1\n{duplicate}\n")
    with pytest.raises(ValueError, match="Ambiguous"):
        check.installed(tmp_path)


def test_stable_source_identity(tmp_path: Path) -> None:
    """Equal file hashes cannot qualify a second commit or a pre-release manifest."""
    manifest = tmp_path / "verified.json"
    record = dict(version="1.1.0", revision="a" * 40, artifacts={"wheel": "b" * 64})
    manifest.write_text(json.dumps(record))
    pin = check.digest(manifest)
    check.match(manifest, pin, record)
    for mismatch in ({"revision": "c" * 40}, {"version": "1.1.0rc1"}):
        with pytest.raises(ValueError):
            check.match(manifest, pin, {**record, **mismatch})
