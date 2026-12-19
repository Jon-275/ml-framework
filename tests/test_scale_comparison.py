"""Scaling controls before measurements. No provider or live workspace."""

import csv
import io
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from examples import scale_comparison as trial


def die(batch: trial.Batch) -> trial.Batch:
    if batch[0][0] == "k00000":
        os._exit(81)
    return trial.score(batch)


def test_skew_and_reordering() -> None:
    plan, features, target = trial.inputs(1000)
    assert sum(m.entity == "u0" for m in plan.population) == 250
    assert len({m.entity for m in plan.population}) == 500
    expected = trial.score(features)
    report = trial.aggregate(plan, expected, target)
    assert report.rows == 1000 and report.units == 500
    for mode in trial.MODES:
        with patch.object(trial, "dispatch", wraps=trial.dispatch) as send:
            actual = trial.scored(features, mode)
        if mode != "serial":
            batches = [features[i : i + 128] for i in range(0, len(features), 128)]
            send.assert_called_once_with(batches[::-1], mode)
        assert actual == expected
        assert trial.aggregate(plan, actual, target) == report
    assert trial.rank((("b", 1), ("a", 1), ("c", 2))) == ("c", "a", "b")
    assert trial.score((("a", 0), ("b", 1))) == (("a", 1), ("b", 18))


@pytest.mark.parametrize("damage", ["duplicate", "extra", "score", "missing"])
def test_bad_merge(damage: str, capsys: pytest.CaptureFixture[str]) -> None:
    def bad(part: trial.Batch) -> trial.Batch:
        scores = trial.score(part)
        if damage == "duplicate":
            return (scores[1], *scores[1:])
        if damage == "extra":
            return (*scores, ("other", 1))
        if damage == "score":
            return ((scores[0][0], 41), *scores[1:])
        return scores[1:]

    with patch.object(trial, "dispatch", side_effect=lambda parts, mode: map(bad, parts)):
        assert trial.main(["100", "batch", "1"]) == 2
    assert capsys.readouterr().out == ""


def test_worker_death_and_recovery(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    marker = tmp_path / "control.sqlite"
    marker.write_text("PRIVATE")
    with patch.object(trial, "score", die):
        assert trial.main(["1000", "pool", "1"]) == 2
    out, err = capsys.readouterr()
    assert not out and "PRIVATE" not in err
    assert trial.main(["1000", "serial", "1"]) == 0
    (row,) = csv.DictReader(io.StringIO(capsys.readouterr().out))
    assert row["mode"] == "serial" and row["rows"] == "1000"
    assert list(tmp_path.iterdir()) == [marker] and marker.read_text() == "PRIVATE"


def test_storage_and_limits(capsys: pytest.CaptureFixture[str]) -> None:
    for args in ([], ["0", "serial", "1"], ["100", "=PRIVATE", "1"], ["100", "pool", "4"]):
        assert trial.main(args) == 2
    with patch.object(Path, "read_bytes", return_value=b"PRIVATE"):
        assert trial.main(["100", "batch", "1"]) == 2
    with patch.object(trial, "save", side_effect=OSError("PRIVATE")):
        assert trial.main(["100", "serial", "2"]) == 2
    out, err = capsys.readouterr()
    assert not out and "PRIVATE" not in err


def test_published_matrix() -> None:
    import math

    path = Path(__file__).resolve().parents[1] / "docs" / "roadmap" / "scaling.csv"
    with path.open() as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == list(trial.HEADER)
        records = list(reader)
    assert len(records) == 27
    assert {(int(r["rows"]), r["mode"], int(r["repeat"])) for r in records} == {
        (n, m, i) for n in trial.SIZES for m in trial.MODES for i in (1, 2, 3)
    }
    for size in trial.SIZES:
        inputs = trial.inputs(size)
        expected = trial.signature(*inputs, "serial")[0]
        for row in records:
            if int(row["rows"]) == size:
                assert row["digest"] == expected
                times = [float(row[field]) for field in trial.HEADER[3:8]]
                assert all(math.isfinite(t) and t > 0 for t in times)
                assert sum(times[:4]) == pytest.approx(times[-1], abs=0.0003)
                assert math.isfinite(float(row["parent_mib"])) and float(row["parent_mib"]) > 0
                assert (float(row["child_mib"]) > 0) == (row["mode"] == "pool")


def test_guide_uses_single_rounding() -> None:
    from decimal import ROUND_HALF_UP, Decimal
    from statistics import median

    root = Path(__file__).resolve().parents[1] / "docs" / "roadmap"
    with (root / "scaling.csv").open() as data:
        samples = list(csv.DictReader(data))
    guide = (root / "scaling.md").read_text()

    def display(t: Decimal) -> str:
        return str(t.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

    for n in trial.SIZES:
        for mode in trial.MODES:
            rows = [s for s in samples if int(s["rows"]) == n and s["mode"] == mode]
            fields = [display(median(Decimal(r[k]) for r in rows)) for k in trial.HEADER[3:8]]
            times = [Decimal(r["total_ms"]) for r in rows]
            interval = f"{display(min(times))}–{display(max(times))}"
            assert "| " + " | ".join([f"{n:,}", mode.title(), *fields, interval]) + " |" in guide
