"""Compare local experimental paths to the original full-input workflow."""

import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from examples import capacity_stages as stages
from examples import scale_comparison as serial
from examples.capacity_alternatives import bounded_signature
from examples.capacity_profiles import BATCH_ROWS, training_rows


def test_chunked_parser_matches_every_cell(tmp_path: Path) -> None:
    path = tmp_path / "input.csv"
    with path.open("w", newline="") as stream:
        csv.writer(stream).writerows(training_rows("gtm", 10000, 4))
    expected = stages.intake(path, 10000, 4)
    actual = stages.intake(path, 10000, 4, "bounded")
    assert expected.flags.c_contiguous and actual.flags.c_contiguous
    assert np.array_equal(expected, actual, equal_nan=True)
    lines = path.read_bytes().splitlines(keepends=True)
    for bad in (lines[:-1], lines + lines[:1], lines[:BATCH_ROWS] + lines[BATCH_ROWS - 1 : -1]):
        path.write_bytes(b"".join(bad))
        for mode in ("serial", "bounded"):
            with pytest.raises(ValueError):
                stages.intake(path, 10000, 4, mode)


def test_bounded_global_order_and_one_assessment(tmp_path: Path) -> None:
    plan, features, _ = serial.inputs(100)
    scores = serial.score(features)
    labels = tuple(float(value > 50) for _, value in scores)
    for i, changes in enumerate(({}, {"min_rows": 101})):
        active = plan.model_copy(update=changes)
        report = serial.aggregate(active, scores, labels)
        assert report.blockers == (() if i == 0 else ("insufficient rows",))
        expected, _ = serial.signature(active, features[::-1], labels[::-1], "serial")
        with (
            patch("examples.capacity_alternatives.BATCH_ROWS", 17),
            patch.object(serial, "aggregate", wraps=serial.aggregate) as compare,
            patch.object(serial, "score", wraps=serial.score) as score,
        ):
            actual, _ = bounded_signature(tmp_path / str(i), active, features[::-1], labels[::-1])
        assert actual == expected
        compare.assert_called_once()
        assert [len(call.args[0]) for call in score.call_args_list] == [17] * 5 + [15]


def test_both_panel_paths_reject_bad_keys(tmp_path: Path) -> None:
    plan, features, labels = serial.inputs(100)
    for i, bad in enumerate(
        (features[:-1], features[:-1] + features[:1], features[1:] + (("other", 5),))
    ):
        with pytest.raises(ValueError):
            serial.signature(plan, bad, labels, "serial")
        with pytest.raises(ValueError):
            bounded_signature(tmp_path / str(i), plan, bad, labels)


@pytest.mark.parametrize("mode", ["serial", "bounded"])
def test_changed_output_stops_each_mode(tmp_path: Path, mode: str) -> None:
    def corrupt(path: Path, digest: str) -> None:
        serial.save(path, digest)
        path.write_text("missing")

    with (
        patch.object(stages, "inputs", return_value=serial.inputs(100)),
        patch.object(stages, "save", corrupt),
    ):
        with pytest.raises(ValueError, match="receipt"):
            stages.measure(tmp_path, 80000, "repeated", 1, mode)


@pytest.mark.parametrize("key", ["source", "digest"])
def test_missing_or_changed_serial_evidence_is_refused(key: str) -> None:
    from examples.capacity_summary import reference_trials

    root = Path(__file__).resolve().parents[1] / "examples/fixtures/measurements/capacity"
    with (root / "stages.csv").open() as stream:
        records = list(csv.DictReader(stream))
    with pytest.raises(ValueError):
        reference_trials(records[:-1])
    with pytest.raises(ValueError):
        reference_trials([*records[:-1], {**records[-1], key: "0" * 64}])


def test_paired_publication_and_thresholds() -> None:
    from statistics import median

    from examples.capacity_summary import summary

    root = Path(__file__).resolve().parents[1] / "examples/fixtures/measurements/capacity"
    with (root / "alternatives.csv").open() as stream:
        records = list(csv.DictReader(stream))
    assert summary(records, "alternatives") == (root / "alternatives-summary.csv").read_text()
    with pytest.raises(ValueError):
        summary(records[:-1], "alternatives")
    for field in ("source", "digest"):
        changed = [{**row, field: "0" * 64} for row in records]
        with pytest.raises(ValueError, match="different input or result"):
            summary(changed, "alternatives")
    for name in ("gtm", "repeated"):
        rows = [row for row in records if row["name"] == name]
        for measure in ("wall_ms", "peak_mib"):
            original, alternative = [
                [float(row[measure]) for row in rows if row["mode"] == mode]
                for mode in ("serial", "bounded")
            ]
            assert len(original) == len(alternative) == 3
            assert median(alternative) > 0.85 * median(original)


def test_revision_and_temporal_replay() -> None:
    from itertools import permutations

    from examples.capacity_alternatives import Point, replay_partitions

    rows = (
        Point("a", 0, 0, 0, 3, 0),
        Point("b", 1, 1, 0, 1, 0),
        Point("c", 2, 2, 0, 2, 1),
        Point("d", 3, 3, 0, 2, 0),
        Point("b", 1, 5, 1, 9, 1),
    )
    start = replay_partitions((rows[:3], rows[3:]), through=4, split=2, purge=1)
    assert start.train == ("a",) and start.purged == ("b",) and start.test == ("c", "d")
    assert start.order == ("a", "c", "d", "b") and start.total == 8
    assert start.auc == (1, 2)
    assert start == replay_partitions((rows[:4],), through=4, split=2, purge=1)
    later = replay_partitions((rows,), through=5, split=2, purge=1)
    assert later.total == 16 and later.order == ("b", "a", "c", "d")
    assert later.auc == (5, 8) and later.digest != start.digest
    for order in permutations(rows):
        assert (
            replay_partitions((order[:1], order[1:3], order[3:]), through=5, split=2, purge=1)
            == later
        )
    with pytest.raises(ValueError, match="duplicate"):
        replay_partitions((rows, rows[2:3]), through=5, split=2, purge=1)
    with pytest.raises(ValueError, match="event"):
        replay_partitions((rows, (Point("a", 1, 4, 2, 3, 1),)), through=5, split=2, purge=1)
