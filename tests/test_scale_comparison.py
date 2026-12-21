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

    path = Path(__file__).resolve().parents[1] / "examples/fixtures/measurements" / "scaling.csv"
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


def test_summary_uses_single_rounding() -> None:
    from decimal import ROUND_HALF_UP, Decimal
    from statistics import median

    root = Path(__file__).resolve().parents[1] / "examples/fixtures/measurements"
    with (root / "scaling.csv").open() as data:
        samples = list(csv.DictReader(data))
    observed = []

    def display(t: Decimal) -> str:
        return str(t.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

    for n in trial.SIZES:
        for mode in trial.MODES:
            rows = [s for s in samples if int(s["rows"]) == n and s["mode"] == mode]
            fields = [display(median(Decimal(r[k]) for r in rows)) for k in trial.HEADER[3:8]]
            times = [Decimal(r["total_ms"]) for r in rows]
            interval = f"{display(min(times))}–{display(max(times))}"
            observed.append([f"{n:,}", mode.title(), *fields, interval])
    with (root / "scaling-expected.csv").open() as stream:
        assert observed == list(csv.reader(stream))


def test_capacity_receipt_and_legacy_signature(tmp_path: Path) -> None:
    from examples import capacity_stages as stages

    with patch.object(stages, "inputs", return_value=trial.inputs(100)):
        sample = stages.measure(tmp_path, 10000, "repeated", 1)
    assert sample.digest == trial.signature(*trial.inputs(100), "serial")[0]
    assert sample.fit_ms is sample.intake_ms is None
    assert sample.output_bytes == 64 and sample.retries == 1
    with pytest.raises(FileExistsError):
        trial.save(tmp_path / "receipt", "different")
    (tmp_path / "receipt").write_text("changed")
    with pytest.raises(ValueError, match="receipt"):
        stages.retry(tmp_path / "receipt", sample.digest)


@pytest.mark.parametrize("name", ["gtm", "finance"])
def test_training_replay_uses_earlier_periods_only(tmp_path: Path, name: str) -> None:
    import numpy as np
    from examples import capacity_stages as stages

    sample = stages.measure(tmp_path, 10000, name, 4)
    assert sample.fit_ms and sample.intake_ms and sample.score_ms
    assert sample.evaluated == 2000
    path = tmp_path / "input.csv"
    data = stages.intake(path, 10000, 4)
    model = stages.fit(name, data)
    reference = stages.score(name, model, data)
    data[8000:, 3] += 1
    revised = stages.score(name, stages.fit(name, data), data)
    assert np.array_equal(reference, revised)
    assert stages.summarize(name, data, revised)[0] != sample.digest
    revised[0] = float("nan")
    with pytest.raises(ValueError):
        stages.summarize(name, data, revised)
    rows = path.read_bytes().splitlines(keepends=True)
    for bad in (rows[:-1], rows[:-1] + rows[:1]):
        path.write_bytes(b"".join(bad))
        with pytest.raises(ValueError):
            stages.intake(path, 10000, 4)


def test_failed_capacity_trial_leaves_a_visible_stop(tmp_path: Path) -> None:
    import subprocess

    from examples import capacity_stages as stages
    from examples.capacity_profiles import Host

    host = Host("Apple M5 Pro", "26.7.3", "arm64", "3.12.16", 15, 24, 5, 200, 2, 1)
    output = tmp_path / "attempt.csv"
    with (
        patch.object(stages, "observe", return_value=host),
        patch.object(
            subprocess, "run", side_effect=subprocess.TimeoutExpired("private", 60)
        ) as launch,
    ):
        with pytest.raises(subprocess.TimeoutExpired):
            stages.run(output)
        assert launch.call_count == 1
        with pytest.raises(FileExistsError):
            stages.run(output)
    with output.open() as stream:
        (failure,) = csv.DictReader(stream)
    assert failure["status"] == "TimeoutExpired" and not failure["digest"]
    assert "private" not in output.read_text()


def test_capacity_publication_reconciles_every_process() -> None:
    from examples.capacity_summary import summary

    root = Path(__file__).resolve().parents[1] / "examples/fixtures/measurements/capacity"
    with (root / "stages.csv").open() as stream:
        records = list(csv.DictReader(stream))
    with (root.parent / "scaling.csv").open() as stream:
        historical = {row["digest"] for row in csv.DictReader(stream) if row["rows"] == "10000"}
    assert historical == {records[0]["digest"]}
    actual = summary(records)
    assert actual == (root / "stages-summary.csv").read_text()
    assert len(actual.splitlines()) == 16
    with pytest.raises(ValueError):
        summary(records[:-1])
    for field, value in (
        ("digest", "0" * 64),
        ("status", "failed"),
        ("rows", "1"),
        ("peak_mib", "nan"),
        ("score_ms", "0"),
        ("fit_ms", "12"),
        ("load", "13"),
    ):
        with pytest.raises(ValueError):
            summary([{**records[0], field: value}, *records[1:]])
