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

    root = Path(__file__).resolve().parents[1] / "docs/roadmap/enhancements"
    with (root / "stages.csv").open() as stream:
        records = list(csv.DictReader(stream))
    with pytest.raises(ValueError):
        reference_trials(records[:-1])
    with pytest.raises(ValueError):
        reference_trials([*records[:-1], {**records[-1], key: "0" * 64}])


def test_paired_publication_and_thresholds() -> None:
    from statistics import median

    from examples.capacity_summary import summary

    root = Path(__file__).resolve().parents[1] / "docs/roadmap/enhancements"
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
