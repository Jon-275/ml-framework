"""Measure only complete, private, recoverable local runs."""

import csv
import io
import math
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from examples import local_workloads as trial


def test_clean_cli(tmp_path: Path) -> None:
    sentinel = tmp_path / "control.sqlite"
    sentinel.write_text("PRIVATE")
    program = Path(trial.__file__).resolve()
    done = subprocess.run(
        [sys.executable, "-BI", str(program), "180", "1"],
        cwd=tmp_path,
        env={"TMPDIR": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=150,
    )
    assert done.returncode == 0, done.stderr
    assert done.stderr == "" and "PRIVATE" not in done.stdout and str(tmp_path) not in done.stdout
    (row,) = csv.DictReader(io.StringIO(done.stdout))
    assert tuple(row) == trial.COLUMNS
    assert tuple(map(int, list(row.values())[:5])) == (180, 1, 108, 36, 36)
    assert all(math.isfinite(float(v)) and float(v) > 0 for v in row.values())
    assert sentinel.read_text() == "PRIVATE" and list(tmp_path.iterdir()) == [sentinel]


@pytest.mark.parametrize("fault", ["model", "receipt", "score", "unused_source"])
def test_corrupt_copy(
    fault: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import duckdb

    original = shutil.copytree
    seen = []

    def damage(root: Path, dest: Path) -> Path:
        original(root, dest)
        seen.append(root)
        if fault == "model":
            next((dest / "artifacts").glob("*.joblib")).write_bytes(b"PRIVATE")
        elif fault == "unused_source":
            # Cached replay never reads this CSV. Only the copy inventory can catch it.
            csv_file = next((dest / "sources").glob("*.csv"))
            data = csv_file.read_bytes()
            csv_file.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        elif fault == "receipt":
            (dest / "control.sqlite").unlink()
        else:
            with duckdb.connect(str(dest / "analytics.duckdb")) as db:
                db.execute("UPDATE prediction_rows SET probability=0")
        assert trial.inventory(root) != trial.inventory(dest)
        return dest

    monkeypatch.setattr(trial, "copytree", damage)
    assert trial.main(["180", "1"]) == 1
    assert len(seen) == 1 and not seen[0].parent.exists()
    out, err = capsys.readouterr()
    assert out == "" and err == "Local trial failed. No measurement was published.\n"


def test_no_output_after_failure(capsys: pytest.CaptureFixture[str]) -> None:
    with patch.object(trial, "measure", side_effect=ValueError("PRIVATE")):
        assert trial.main(["180", "1"]) == 1
    for args in ([], ["100000000000", "2"], ["180", "4"], ["180", "1", "PRIVATE"]):
        assert trial.main(args) == 1
    out, err = capsys.readouterr()
    assert out == "" and "PRIVATE" not in err


def test_reference_has_every_size_and_repeat() -> None:
    path = Path(__file__).resolve().parents[1] / "examples/fixtures/measurements" / "workloads.csv"
    with path.open() as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == list(trial.COLUMNS)
        rows = list(reader)
    assert sorted((int(s["rows"]), int(s["repeat"])) for s in rows) == [
        (n, r) for n in (1311, 1500, 8800, 17379) for r in (1, 2, 3)
    ]
    for row in rows:
        assert sum(int(row[name]) for name in ("train", "validate", "reserved")) == int(row["rows"])
        assert all(math.isfinite(float(v)) and float(v) > 0 for v in row.values())
