"""Compare the walkthrough to hand-selected versions for every observation."""

import json
import subprocess
import sys
from collections.abc import Iterable, Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from examples import replay_history as demo
from ml_framework.history import Fact

ORIGINAL = {
    ("0042", 3): (10, 1, 2),
    ("0042", 5): (10, 1, 2),
    ("0042", 7): (18, 6, 6),
    ("0042", 9): (18, 6, 6),
    ("0043", 3): ("absent", None, None),
    ("0043", 5): (0, 4, 4),
    ("0043", 7): (0, 4, 4),
    ("0043", 9): (7, 8, 8),
}
CHANGES = {
    ("0042", 5): (12, 1, 5),
    ("0042", 7): (18, 6, 7),
    ("0042", 9): (18, 6, 7),
    ("0043", 3): ("null", 1, 3),
    ("0043", 9): (0, 4, 4),
}


def test_documented_run_in_two_clean_workspaces(tmp_path: Path) -> None:
    results = []
    for flag in ("-BI", "-BIO"):
        result = subprocess.run(
            [sys.executable, flag, demo.__file__],
            cwd=tmp_path,
            env={"TMPDIR": str(tmp_path), "HOME": str(tmp_path)},
            capture_output=True,
            timeout=60,
            check=True,
        )
        assert result.stderr == b"" and not list(tmp_path.iterdir())
        results.append(json.loads(result.stdout))
    assert results[0] == results[1]
    report = results[0]
    assert report["original"] == report["replay"]
    assert report["original"]["preparation"] == demo.ORIGINAL.digest
    assert report["revised"]["preparation"] == demo.REVISED.digest
    assert report["original"]["logical"] == demo.ORIGINAL.logical
    assert report["revised"]["logical"] == demo.REVISED.logical
    assert report["original"]["split"] == report["revised"]["split"]
    assert report["original"]["logical"] != report["revised"]["logical"]
    for name, expected in (("original", ORIGINAL), ("revised", {**ORIGINAL, **CHANGES})):
        view = report[name]
        assert len(view["rows"]) == 8
        observed = {}
        for account, cutoff, sessions, effective, known, part in view["rows"]:
            assert part == {3: "train", 5: "train", 7: "validation", 9: "test"}[cutoff]
            observed[(account, cutoff)] = (sessions, effective, known)
        assert observed == expected
    assert report["changed"] == [list(k) for k in sorted(CHANGES)]


def test_retained_inputs_and_revision_are_independent() -> None:
    original = demo.prepare(demo.ORIGINAL, demo.ORIGINAL.facts, observed="usage-1")
    assert (
        demo.prepare(demo.ORIGINAL, reversed(demo.ORIGINAL.facts), observed="usage-1") == original
    )
    with pytest.raises(ValueError, match="revision differs"):
        demo.prepare(demo.ORIGINAL, demo.REVISED.facts, observed="usage-2")
    future = demo.fact("0042", 1, 12, 41)
    for records in (demo.REVISED.facts, (*demo.ORIGINAL.facts, future)):
        with pytest.raises(ValueError, match="digest differs"):
            demo.prepare(demo.ORIGINAL, records, observed="usage-1")
    assert demo.prepare(demo.ORIGINAL, demo.ORIGINAL.facts, observed="usage-1") == original


@pytest.mark.parametrize("failure", [2, 3])
def test_interruption_has_no_partial_output(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], failure: int
) -> None:
    def interrupted() -> Iterator[Fact]:
        yield demo.ORIGINAL.facts[0]
        raise TimeoutError("PRIVATE_SOURCE")

    opened: list[str] = []
    source = demo.source

    def reopen(revision: demo.Revision) -> tuple[str, Iterable[Fact]]:
        opened.append(revision.version)
        if len(opened) == failure:
            return revision.version, interrupted()
        return source(revision)

    with monkeypatch.context() as patch:
        patch.setattr(demo, "source", reopen)
        assert demo.main() == 1
    assert opened == ["usage-1", "usage-2", "usage-1"][:failure]
    out = capsys.readouterr()
    assert not out.out and "PRIVATE_SOURCE" not in out.err and "Replay stopped" in out.err
    assert demo.main() == 0


def test_changes_never_replace_historical_evidence(tmp_path: Path) -> None:
    sentinel = tmp_path / "usage-1.csv"
    sentinel.write_text("previous extract")
    original = demo.freeze(tmp_path, demo.ORIGINAL)
    prior = tmp_path / "snapshots" / "usage-1"
    saved = {p.name: p.read_bytes() for p in prior.iterdir()}
    assert sentinel.read_text() == "previous extract"
    demo.freeze(tmp_path, demo.REVISED)
    assert demo.freeze(tmp_path, demo.ORIGINAL) == original
    assert {p.name: p.read_bytes() for p in prior.iterdir()} == saved


def test_unexpected_output_is_not_published(tmp_path: Path) -> None:
    owner = replace(demo.ORIGINAL, logical="0" * 64)
    with pytest.raises(ValueError):
        demo.freeze(tmp_path, owner)
    assert not (tmp_path / "snapshots" / "usage-1").exists()
