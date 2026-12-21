"""A text view consumes only the same authorized saved projection."""

import json
from pathlib import Path

import pytest
from ml_contracts.analysis import AnalysisRecord


def test_ext_view(tmp_path: Path) -> None:
    """Compare the exact approved numbers, flag hostile content and preserve withheld reasons."""
    from ml_delivery.model_io import bind_ports
    from ml_reporting.text import render_text

    live = True
    io = bind_ports(tmp_path, authorize=lambda: live)
    data = json.loads(
        (Path(__file__).parent / "fixtures/workflow/expenses-analysis.json").read_bytes()
    )
    data["decision"]["question"] = "=DANGER ![read](https://invalid) <img> | Benefit?"

    def present(request: str) -> str:
        record = AnalysisRecord.model_validate_json(json.dumps(data))
        digest = io.write("analysis.json", record.canonical())
        io.publish(digest, run_id=record.run_id, request_id=request)
        return digest

    digest = present("original")
    run = data["run_id"]
    files = {file: file.read_bytes() for file in tmp_path.rglob("*") if file.is_file()}
    text = render_text(io.reports, digest, run_id=run)
    assert all(fragment not in text for fragment in ("![read]", "https://", "<img>", "=DANGER"))
    for fragment in ("USD", "3.0", "1000", "Six independent units", "blocked", "Benefit?", "C12"):
        assert fragment in text
    assert files == {file: file.read_bytes() for file in tmp_path.rglob("*") if file.is_file()}
    data["metrics"][0]["support"]["units"] = 2
    data["diagnostics"] = ["PRIVATE"]
    private = present("group")
    text = render_text(io.reports, private, run_id=run)
    assert "PRIVATE" not in text and "suppressed" in text and "Privacy" in text
    with pytest.raises(ValueError):
        render_text(io.reports, digest, run_id="different")
    live = False
    with pytest.raises(PermissionError):
        render_text(io.reports, digest, run_id=run)
