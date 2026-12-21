"""Prove one seasonal comparison across multiple horizons without touching the reserve."""

import json
import math
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from ml_contracts.workflow import WorkflowSpec
from ml_delivery.workflow_spec import resolve


def design(periods: int = 1008) -> WorkflowSpec:
    """Use the complete portable forecast example and a longer scale-failure variant."""
    spec = resolve(
        (Path(__file__).parent / "fixtures/workflow/forecast.yaml").read_bytes()
    ).document()
    spec["data"]["expected_rows"] = periods * 3
    if periods > 1008:
        spec["data"]["cutoff"] = "2025-05-01T00:00:00Z"
    return resolve(spec).spec()


def source(
    periods: int = 1008, *, flat_until: int = 0, flat_after: int = 10**6, tail: float = 0
) -> bytes:
    """Reproduce the synthetic hourly grid, including optional isolated fault injections."""
    rows = []
    for hour in range(periods):
        instant = (
            (datetime(2025, 1, 1, tzinfo=UTC) + timedelta(hours=hour))
            .isoformat()
            .replace("+00:00", "Z")
        )
        for i in range(3):
            value = round(
                40 + 5 * i + 8 * math.sin(hour * math.pi / 12) + math.sin(hour * 0.73 + i), 4
            )
            if i == 0 and (hour < flat_until or hour >= flat_after):
                value = 20
            if hour >= periods - 168:
                value += tail
            rows.append(f"meter{i},{instant},{value},{instant}")
    return ("Site,Date,Demand,Mature\n" + "\n".join(reversed(rows)) + "\n").encode()


def test_forecast() -> None:
    """Measure both nested lead windows, check tail isolation and reproduce the primary gain."""
    from ml_delivery.workflow_forecast import execute, inspect_design, verify_panel

    spec = design()
    raw = source()
    assert inspect_design(spec, raw) == dict(train=1008, validation=1512, audit=504, purged=0)
    args = dict(run_id="forecast", config_id=spec.digest(), runtime_digest="1" * 64)
    bundle, panel, record = execute(
        spec, raw, run_id="forecast", config_id=spec.digest(), runtime_digest="1" * 64
    )
    counts = inspect_design(spec, raw)
    verify_panel(spec, raw, panel, counts)
    for key in ("site", "scale", "actual", "lead", "baseline", "naive"):
        edited = json.loads(panel)
        edited["rows"][0][key] = 0
        with pytest.raises(ValueError):
            verify_panel(spec, raw, json.dumps(edited).encode(), counts)
    body = json.loads(panel)
    rows = body["rows"]
    assert len(rows) == len({(r["site"], r["target"]) for r in rows}) == 1512
    assert len({r["origin"] for r in rows}) == 3 and max(r["lead"] for r in rows) == 168
    assert max(r["target"] for r in rows) < "2025-02-05"
    assert body["training_counts"] == [1008, 1512, 2016]
    assert len(body["lead_errors"]) == 168
    assert bundle and sha256(bundle).hexdigest() == record.reproduction.model
    assert record.reproduction.input == sha256(raw).hexdigest()
    primary = record.metrics[0]
    assert primary.id == "mase" and "168" in primary.scope and primary.support.rows == 1512
    assert primary.uncertainty.usable == 1000 and primary.support.series == 3
    assert primary.candidate == pytest.approx(
        np.mean([abs(r["candidate"] - r["actual"]) / r["scale"] for r in rows])
    )
    assert any(m.id == "mase" and m.support.rows == 216 for m in record.metrics)
    assert any(m.id == "bias" and m.gain is None for m in record.metrics)
    assert any("naive" in m.scope for m in record.metrics)
    assert record.decision.verdict == "blocked" and "10" in " ".join(record.decision.blockers)
    assert record.data.audit == 504 and record.data.delivered == 1512
    _, changed, other = execute(spec, source(tail=10000), **args)
    assert (
        json.loads(changed)["rows"] == rows
        and other.reproduction.input != record.reproduction.input
    )


def test_invalid_grid() -> None:
    """Reject calendar holes, duplicates, late observations and late zero scale on fixed cohorts."""
    from ml_delivery.workflow_forecast import inspect_design

    spec = design()
    rows = source().splitlines()
    for invalid in [
        rows[:-1],
        [*rows[:-1], rows[1]],
        [*rows[:-1], rows[-1].rsplit(b",", 1)[0] + b",2025-02-01T00:00:00Z"],
    ]:
        with pytest.raises(ValueError):
            inspect_design(spec, b"\n".join(invalid))
    first = inspect_design(spec, source(flat_until=336))
    assert first["validation"] == 1008 and first["train"] == 672
    with pytest.raises(ValueError, match="scale"):
        inspect_design(design(1680), source(1680, flat_after=504))


def test_forecast_execution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The CLI and public execution service use the same immutable forecast roster."""
    from ml_delivery import Workflow

    monkeypatch.chdir(tmp_path)
    plan = design()
    Path(plan.data.source).write_bytes(source())
    run = Workflow.from_draft(plan.model_dump(mode="json"), workspace="work").run(
        request_id="forecast"
    )
    assert run.require_success().details["split_counts"]["audit"] == 504
    assert run.report_id and run.decision


@pytest.mark.parametrize(("size", "flat", "excluded"), [(1008, 336, 840), (1680, 0, 1008)])
def test_exclusions(tmp_path: Path, size: int, flat: int, excluded: int) -> None:
    """Account for each omitted observation in the same way across clients."""
    from dataclasses import replace

    from ml_delivery import Workflow
    from ml_delivery.agent_adapter import dispatch
    from tests.test_workflow_16 import Recorder, request

    spec = design(size)
    draft = tmp_path / "config.json"
    draft.write_text(spec.model_dump_json())
    (tmp_path / spec.data.source).write_bytes(source(size, flat_until=flat))
    flow = Workflow.load(str(draft), workspace=str(tmp_path / "work"))
    checked = flow.check_data().require_valid()
    counts = checked.details["split_counts"]
    assert sum(counts.values()) == spec.data.expected_rows
    assert counts["excluded"] == excluded
    assert dict(checked.split_view().counts) == counts
    assert "excluded" in checked.split_view()._repr_html_()
    raw = request("check-data", path=draft.name)
    broker = Recorder(tmp_path, raw)
    broker.grant = replace(broker.grant, config_id=spec.digest())
    broker.approve_source(spec.data.source)
    result = dispatch(raw, broker=broker)
    assert result["data_valid"] and result["details"]["split_counts"] == counts
    if flat:
        receipt = flow.run(request_id="short").require_success()
        assert receipt.details["split_counts"] == counts
