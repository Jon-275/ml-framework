"""Rehearse the first-run exercise without recording a human pilot."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from examples.prepare_analyst_review import prepare
from ml_delivery.cli import main


def hashes(folder: Path) -> dict[str, str]:
    return {
        file.relative_to(folder).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in folder.rglob("*")
        if file.is_file()
    }


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


@pytest.mark.parametrize("seed,blocked", [(0, "B.csv"), (1, "A.csv")])
def test_private_exercise(
    tmp_path: Path, seed: int, blocked: str, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "PRIVATE"
    prepare(root, seed)
    assert capsys.readouterr() == ("", "")
    packet = root / "participant"
    decision = packet / "renewal-review"
    originals = hashes(root)
    assert set(hashes(packet)) == {
        "A.csv",
        "B.csv",
        *(
            "renewal-review/" + name + ".json"
            for name in (
                "fields",
                "models/renewal",
                "policies/renewal",
                "decision",
                "output",
                "operations",
            )
        ),
    }
    answers = json.loads((root / "key.json").read_text())
    assert answers["seed"] == seed and answers["blocked"] == blocked
    assert answers["files"] == hashes(packet)
    assert root.stat().st_mode & 0o077 == 0
    link = tmp_path / "link"
    link.symlink_to(root, target_is_directory=True)
    for existing in (root, link):
        with pytest.raises(FileExistsError):
            prepare(existing, seed)
    assert hashes(root) == originals
    work = tmp_path / "attempt"

    def invoke(*args: str, code: int = 0) -> dict[str, Any]:
        assert main(["--workspace", str(work), *args]) == code
        out, err = capsys.readouterr()
        if code:
            assert not out and "PRIVATE" not in err and "Traceback" not in err
        result = json.loads(err if code else out)
        assert isinstance(result, dict)
        return result

    clean = "A.csv" if blocked == "B.csv" else "B.csv"
    mapping = ("--mapping", str(decision / "fields.json"))
    inputs = (*mapping, "--input", str(packet / clean))
    other = (*mapping, "--input", str(packet / blocked))
    valid = invoke("inspect-data", *inputs)
    assert valid["issues"] == [] and valid["unique_keys"] == 1600
    refused = invoke("inspect-data", *other)
    assert refused["rejected_rows"] == 0 and refused["issue_counts"] == {"total_mismatch": 1}
    assert refused["issues"][0]["row"] == 0
    assert invoke("freeze-data", *other, "--snapshot", "bad", code=2)["code"] == "INVALID_INPUT"
    assert not (work / "snapshots" / "bad").exists()
    rows = read_csv(packet / clean)
    total = sum(int(r["Sessions"]) for r in rows)
    assert total + 1 == sum(int(r["Sessions"]) for r in read_csv(packet / blocked))
    assert total == int(
        json.loads((decision / "fields.json").read_text())["controls"][0]["expected"]
    )
    assert {r["Account"] for r in rows}.isdisjoint(
        {r["Account"] for r in read_csv(root / "template" / "example.csv")}
    )
    invoke("freeze-data", *inputs, "--snapshot", "train")
    profile = invoke("profile-data", "--snapshot", "train", "--task", "classification")
    assert profile["issue_counts"]["blockers"] == 0 and not profile["authorized"]
    run = invoke(
        "run",
        "--model",
        str(decision / "models" / "renewal.json"),
        "--policy",
        str(decision / "policies" / "renewal.json"),
        "--snapshot",
        "train",
        "--run-id",
        "fit",
    )
    export = ("export-scores", "--decision", str(decision), "--run-id", "fit", "--destination")
    saved = work / "export"
    result = invoke(*export, str(saved))
    assert result == json.loads((saved / "manifest.json").read_text())
    assert result["split_digest"] == profile["split_digest"] == run["split_digest"]
    assert result["authorized"] is False and result["rows"] == 1600
    scored = read_csv(saved / "scores.csv")
    assert len(scored) == 1600 and "renewed" not in {k.lower() for k in scored[0]}
    assert {json.loads(r["row_key"])[0] for r in scored} == {r["Account"] for r in rows}
    assert Counter(r["partition"] for r in scored) == Counter(result["partitions"])
    assert result["partitions"] == {"train": 960, "validation": 320, "audit": 320, "purged": 0}
    assert [profile[k] for k in ("rows", "validation", "audit", "purged")] == [960, 320, 320, 0]
    files = hashes(saved)
    assert files["scores.csv"] == result["csv_sha256"]
    assert files["comparison.md"] == result["comparison_sha256"]
    assert invoke(*export, str(saved), code=2)["code"] == "IO_ERROR"
    assert hashes(saved) == files
    assert invoke(*export, str(work / "retry")) == result
    assert hashes(root) == originals


def test_interrupted_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys

    from examples import prepare_analyst_review as setup

    def interrupted(directory: Path, rows: int) -> None:
        directory.mkdir()
        raise OSError(f"PRIVATE setup interrupted at {directory}")

    root = tmp_path / "PRIVATE"
    monkeypatch.setattr(sys, "argv", ["prepare", str(root)])
    with monkeypatch.context() as patch:
        patch.setattr(setup, "init_decision", interrupted)
        assert setup.main() == 2
    assert setup.main() == 2
    out, err = capsys.readouterr()
    assert not out and "PRIVATE" not in err and err.count("Setup failed") == 2
    assert not (root / "key.json").exists()
    fresh = tmp_path / "fresh"
    monkeypatch.setattr(sys, "argv", ["prepare", str(fresh)])
    assert setup.main() == 0
    assert capsys.readouterr() == (
        "Ready. Provide a separate copy of the participant folder only.\n",
        "",
    )
    seed = json.loads((fresh / "key.json").read_text())["seed"]
    repeat = tmp_path / "repeat"
    prepare(repeat, seed)
    assert hashes(fresh) == hashes(repeat)
