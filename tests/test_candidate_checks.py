"""Verify the candidate evidence independently of the expensive offline drills."""

import csv
import hashlib
import math
import subprocess
import sys
from pathlib import Path
from statistics import quantiles
from unittest.mock import patch

import pytest
from examples import recovery_profile
from scripts import qualify_candidate as q
from scripts.verify_install import PACKAGES, ROOT


def test_pinned_copy(tmp_path: Path) -> None:
    """No unverified wheel may reach the installer."""
    src = tmp_path / "wrong.whl"
    src.write_bytes(b"substitute")
    with pytest.raises(ValueError):
        q.stage(src, tmp_path / "dest", "0" * 64)
    assert not (tmp_path / "dest").exists()


@pytest.mark.parametrize("output", ["", "Ran 1 test in 1s\nOK (skipped=1)", "Ran 2 tests\nOK"])
def test_missing_walkthrough(output: str) -> None:
    """A successful process can still skip a required walkthrough."""
    with pytest.raises(ValueError):
        q.check_walk(output)


@pytest.mark.parametrize(
    "bad",
    [
        "1,2",
        "1311,1,0,500,200,300,20,2,1",
        "1311,1,1,nan,200,300,20,2,1",
        "1311,1,1,500,200,300,20,2,2",
        "1311,1,1,500,200,0,20,2,1",
        "1311,2,1,500,200,300,20,2,1",
    ],
)
def test_reject_wrong_trial(bad: str) -> None:
    """Reject a mismatched identity, incomplete sample or duplicate effect."""
    with pytest.raises(ValueError):
        q.check_trial(bad, (1311, 1, 1))


def test_inventory_mismatch() -> None:
    """Detect a changed dependency on upgrade or rollback."""
    with pytest.raises(ValueError):
        q.same({"example": "1"}, {"example": "2"})


def test_child_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep operator settings, input and error details private."""
    monkeypatch.setenv("PRIVATE_TEST", "private")
    result = q.run(
        tmp_path,
        sys.executable,
        "-BI",
        "-c",
        "import os,sys; assert os.environ['HOME']==os.environ['TMPDIR']==os.getcwd();"
        "assert 'PRIVATE_TEST' not in os.environ; assert not sys.stdin.read()",
    )
    assert not result.stdout and not result.stderr
    with pytest.raises(ValueError, match="failed") as error:
        q.run(tmp_path, sys.executable, "-BI", "-c", "raise ValueError('secret')")
    assert "secret" not in str(error.value)
    with patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("secret", 180)):
        with pytest.raises(ValueError, match="timed out"):
            q.run(tmp_path, sys.executable, "-BI")


def test_input_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A good direct set cannot compensate for a bad rebuild."""
    digest = hashlib.sha256(b"pinned").hexdigest()
    monkeypatch.setattr(q, "LOCK", digest)
    (tmp_path / "constraints.txt").write_bytes(b"pinned")
    for folder, pins, version in (
        ("old", q.PRIOR, q.OLD),
        ("direct", q.CANDIDATE, q.NEW),
        ("rebuilt", q.CANDIDATE, q.NEW),
    ):
        (tmp_path / folder).mkdir()
        assert set(pins) == set(PACKAGES)
        for name in pins:
            monkeypatch.setitem(pins, name, digest)
            (tmp_path / folder / q.wheel(name, version)).write_bytes(b"pinned")
    prior = tmp_path / "old"
    good = tmp_path / "good"
    good.mkdir()
    q.prepare(good, prior, tmp_path)
    assert len(list(good.glob("*/*.whl"))) == 15
    rebuilt = tmp_path / "rebuilt" / q.wheel("ml_http", q.NEW)
    rebuilt.unlink()
    for fault in ("missing", "symlink", "digest", "extra"):
        dest = tmp_path / fault
        dest.mkdir()
        if fault == "symlink":
            rebuilt.symlink_to(tmp_path / "direct" / rebuilt.name)
        if fault == "digest":
            rebuilt.unlink()
            rebuilt.write_bytes(b"changed")
        if fault == "extra":
            rebuilt.write_bytes(b"pinned")
            (prior / "extra.whl").touch()
        with pytest.raises(ValueError):
            q.prepare(dest, prior, tmp_path)


ROADMAP = ROOT / "engineering/roadmap"


@pytest.mark.parametrize("record", ["candidate", "stable"])
def test_install_matrix(record: str) -> None:
    """Check the two builds, restoration counts and every applicable walkthrough."""
    with (ROADMAP / f"{record}-installs.csv").open() as stream:
        records = list(csv.DictReader(stream))
    expected = [
        (b, p, s)
        for b in ("direct", "rebuilt")
        for p in ("contracts", "engine", "tabular", "forecast")
        for s in ("clean", "upgrade")
    ]
    for row, key in zip(records, expected, strict=True):
        assert (row["build"], row["profile"], row["path"]) == key
        profile = key[1]
        assert int(row["packages"]) > 0
        assert int(row["restored"]) > 0 if key[2] == "upgrade" else row["restored"] == ""
        for metric in ("comparison_s", "history_s", "profile_s"):
            if profile == "contracts" or (profile == "engine" and metric == "profile_s"):
                assert row[metric] == ""
            else:
                assert 0 < float(row[metric]) < math.inf
    report = (ROADMAP / f"{record}.md").read_text()
    for metric in ("comparison_s", "history_s", "profile_s"):
        times = [float(r[metric]) for r in records if r[metric]]
        assert f"| {len(times)} | {min(times):.3f} | {max(times):.3f} |" in report
    for profile in q.PROFILES:
        group = [r for r in records if r["profile"] == profile]
        assert len({r["packages"] for r in group}) == 1
        assert len({r["restored"] for r in group if r["restored"]}) == 1


@pytest.mark.parametrize("record", ["candidate", "stable"])
def test_paired_results(record: str) -> None:
    """Reconcile the workload order, effect counts and every published figure."""
    with (ROADMAP / f"{record}-trials.csv").open() as stream:
        rows = list(csv.reader(stream))
    assert rows.pop(0) == list(recovery_profile.COLUMNS)
    order = [
        (n, i, m)
        for i in range(1, 21)
        for n in (1311, 8800, 17379)
        for m in ((0, 1) if i % 2 else (1, 0))
    ]
    for row, key in zip(rows, order, strict=True):
        q.check_trial(",".join(row), key)
    report = (ROADMAP / f"{record}.md").read_text()
    for size in (1311, 8800, 17379):
        for mode in ("0", "1"):
            group = [r for r in rows if r[0] == str(size) and r[2] == mode]
            figures = []
            for column in (3, 4, 5, 6):
                values = [float(r[column]) for r in group]
                value = (
                    max(values) if column == 4 else quantiles(values, n=100, method="inclusive")[94]
                )
                figures.append(f"{value:.1f}")
            label = "Interrupted" if mode == "1" else "Clean"
            assert f"| {size:,} | {label} | " + " | ".join(figures) + " |" in report


@pytest.mark.parametrize("failure", ["inventory", "upgrade", "rollback"])
def test_failed_matrix_never_reaches_recovery(
    failure: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A broken transition must leave no passing evidence or recovery sample."""
    monkeypatch.setattr(q, "ROOT", tmp_path)
    old = {"ml-contracts": q.OLD}
    new = {"ml-contracts": q.NEW}
    problem = {"ml-contracts": "wrong"}
    installs = [
        new,
        old,
        problem if failure == "upgrade" else new,
        problem if failure == "rollback" else old,
    ]
    if failure == "inventory":
        installs[0] = {}
    with (
        patch.object(q, "prepare"),
        patch.object(q, "install", side_effect=installs),
        patch.object(q, "trials") as trials,
    ):
        with pytest.raises(ValueError, match="inventory"):
            q.qualify(tmp_path, tmp_path)
        trials.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_deprecation_probe(tmp_path: Path) -> None:
    """Both a lost replacement and a hidden digest change must fail the installed probe."""
    q.run(tmp_path, sys.executable, "-BI", "-c", q.WARNINGS)
    for substitution in (
        "import ml_framework.model_registry as r; r.get_registry=lambda: None",
        "import ml_framework.forecast_models as f; f.alias_warning=lambda name: None",
    ):
        with pytest.raises(ValueError, match="failed"):
            q.run(tmp_path, sys.executable, "-BI", "-c", substitution + "\n" + q.WARNINGS)


def test_sequential_qualification() -> None:
    """The stable review follows both checks on the same candidate."""
    with (ROADMAP / "tasks.csv").open() as stream:
        tasks = {row["id"]: row for row in csv.DictReader(stream)}
    assert "M28c" in tasks["M24c"]["depends"].split()
    assert {"M28c", "M24c"} <= set(tasks["M28d"]["depends"].split())
    for key, proof in (("M28c", "drill"), ("M24c", "review")):
        record = tasks[key]
        if record["status"] == "Done":
            assert record["evidence"] == proof + "@docs/roadmap/candidate.md"


@pytest.mark.parametrize("fault", ["backup", "working", "restored", None])
def test_full_profile_audit(tmp_path: Path, fault: str | None) -> None:
    """Exercise real seals in the synced environment and inject each readback failure."""
    run = q.run
    events = []
    expected = [
        ("upgrade", "backup", "create"),
        ("upgrade", "working", "inspect"),
        ("restore", "restored", "inspect"),
    ]

    def audit(root: Path, python: Path, *args: str) -> None:
        """Substitute the synced interpreter for the installer and break one digest."""
        target, action = args[-2:]
        events.append((python.parents[1].name, target, action))
        assert args[:-2] == ("-BI", "-c", q.AUDIT)
        probe = q.AUDIT
        if target == fault:
            probe = probe.replace("eca989ae", "00000000")
        run(root, sys.executable, "-BI", "-c", probe, target, action)
        if target == "working":
            # A later write to the upgrade copy must not reach the rollback copy.
            (root / target / "assessments/audit.sqlite").unlink()

    with (
        patch.object(q, "install", return_value={"pkg": "test"}),
        patch.object(q, "walks", return_value="1,1,1"),
        patch.object(q, "run", side_effect=audit),
    ):
        if fault is None:
            assert len(q.exercise(tmp_path, "direct", "tabular")) == 2
            assert events == expected
        else:
            with pytest.raises(ValueError, match="failed"):
                q.exercise(tmp_path, "direct", "tabular")
            assert (
                events == expected[: 1 + next(i for i, x in enumerate(expected) if x[1] == fault)]
            )


@pytest.mark.parametrize("first", [True, False])
def test_identify_failed_trial(tmp_path: Path, first: bool) -> None:
    """Identify the phase without exposing child output or raw rows."""
    valid = subprocess.CompletedProcess([], 0, "1311,1,0,700,200,0,40,1,1")
    invalid = subprocess.CompletedProcess([], 0, "PRIVATE")
    side_effect = [ValueError("PRIVATE")] if first else [valid, invalid]
    with patch.object(q, "run", side_effect=side_effect), pytest.raises(ValueError) as caught:
        q.trials(tmp_path)
    assert str(caught.value) == f"Recovery failed for rows=1311 pair=1 interrupted={int(not first)}"
