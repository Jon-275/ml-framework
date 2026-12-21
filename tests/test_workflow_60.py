"""Rehearse changes without opening any real consumer workspace."""

from pathlib import Path

import pytest


def test_migrate(tmp_path: Path) -> None:
    """Each schema fault must preserve the full checkpoint and the spent panel."""
    from scripts.check_workflow_upgrade import rehearse

    result = rehearse(tmp_path / "trial")
    assert result["interruptions"] >= 5
    assert result["restored"] == result["backup"]
    assert result["spent_refusals"] == 2
    assert result["installed"] == "unavailable"
    assert result["baseline"] == "1.4.0"
    with pytest.raises(FileExistsError):
        rehearse(tmp_path / "trial")


def test_disagreement(tmp_path: Path) -> None:
    """Never try to recover on changed bytes or close a pending operation."""
    from scripts.check_generation import fingerprint
    from scripts.check_workflow_upgrade import restore

    original = tmp_path / "backup"
    original.mkdir()
    (original / "pending").write_text("original")
    saved = fingerprint(original)
    (original / "pending").write_text("later")
    with pytest.raises(ValueError, match="Backup changed"):
        restore(original, tmp_path / "restore", saved)
    assert not (tmp_path / "restore").exists()
    assert (original / "pending").read_text() == "later"


def test_missing_build(tmp_path: Path) -> None:
    """A source exercise never qualifies an absent installed build."""
    from scripts.check_generation import ProfileBuild
    from scripts.check_workflow_upgrade import installed_trial

    first = ProfileBuild(tmp_path, "1.4.0", tmp_path / "prior", "1" * 64)
    second = ProfileBuild(tmp_path, "1.5.0.dev1", tmp_path / "candidate", "2" * 64)
    with pytest.raises(ValueError, match="regular"):
        installed_trial(tmp_path / "run", first, second, reviewed_changes={})
    assert not (tmp_path / "run").exists()


def test_profile_delta() -> None:
    """Check package membership changes independently of external constraint changes."""
    from scripts.generation_probe import profile_delta

    assert profile_delta({"engine": "1", "obsolete": "2"}, {"engine": "3", "new": "4"}) == (
        (("engine", "1", "3"),),
        (("new", "4"),),
        (("obsolete", "2"),),
    )
