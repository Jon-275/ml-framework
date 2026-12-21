"""Check a temporal Ridge fit against manually recomputed validation errors."""

import json
from datetime import date, timedelta
from pathlib import Path
from statistics import mean, median

import pytest
from ml_contracts.workflow import WorkflowSpec
from ml_delivery.workflow_spec import resolve


def profile(name: str) -> WorkflowSpec:
    """Read a portable synthetic workflow without relying on installed templates."""
    return resolve((Path(__file__).parent / f"fixtures/workflow/{name}.yaml").read_bytes()).spec()


def observations(*, constant: bool = False, reserve: str | None = None) -> bytes:
    """Keep each site in every time window with a next-day delivery clock."""
    lines = ["Site,Date,Load,Known,Value,Mature"]
    for day in range(50):
        then = date(1990, 1, 1) + timedelta(days=day)
        now = f"{then}T00:00:00Z"
        tomorrow = f"{then + timedelta(days=1)}T00:00:00Z"
        for site in range(30):
            load = (day * 3 + site) % 41
            value = str(5 if constant else 3 * load - 25 + day % 7)
            if reserve and day >= 40:
                value = reserve
            lines.append(f"s{site:03},{now},{load},{now},{value},{tomorrow}")
    return ("\n".join(lines) + "\n").encode()


def test_reg() -> None:
    """Compare all 300 holdout residuals with a single frozen training baseline."""
    from ml_delivery.workflow_tabular import execute, inspect_design, verify_panel

    spec = profile("regression")
    source = observations()
    counts = inspect_design(spec, source)
    assert counts == dict(train=900, validation=300, audit=300, purged=0)
    model, panel, record = execute(
        spec, source, run_id="reg", config_id=spec.digest(), runtime_digest="a" * 64
    )
    assert model and record.data.delivered == 1500
    verify_panel(spec, source, panel, counts)
    rows = json.loads(panel)["rows"]
    baseline = median(int(s.split(b",")[4]) for s in source.splitlines()[1:901])
    assert all(r["baseline"] == baseline for r in rows)
    assert all(r["label"] is None for r in rows if r["partition"] != "validation")
    residuals = [r["candidate"] - r["label"] for r in rows if r["partition"] == "validation"]
    assert len(residuals) == 300
    mae, rmse, bias = record.metrics
    assert mae.candidate == pytest.approx(mean(map(abs, residuals)))
    assert rmse.candidate == pytest.approx(mean(x * x for x in residuals) ** 0.5)
    assert bias.candidate == pytest.approx(mean(residuals)) and bias.gain is None
    assert mae.support.units == 30 and mae.uncertainty.usable == 1000
    assert "95th" in " ".join(record.diagnostics)
    other, second, _ = execute(
        spec,
        observations(reserve="sealed"),
        run_id="r2",
        config_id=spec.digest(),
        runtime_digest="a" * 64,
    )
    assert model == other and panel == second
    rows[0]["unit"] = "changed"
    with pytest.raises(ValueError):
        verify_panel(spec, source, json.dumps(dict(counts=counts, rows=rows)).encode(), counts)


def test_constant_target() -> None:
    """Undefined scale is distinct from zero error and cannot generate improvement."""
    from ml_delivery.workflow_tabular import execute

    spec = profile("regression")
    _, _, record = execute(
        spec,
        observations(constant=True),
        run_id="r1",
        config_id=spec.digest(),
        runtime_digest="a" * 64,
    )
    assert record.metrics[0].gain == 0 and record.decision.verdict == "retain_baseline"
    assert "zero" in " ".join(record.diagnostics).lower()


def test_refuse_bad_inputs() -> None:
    """An invalid value, a late observation and an unsupported target must stop fitting."""
    from ml_delivery.workflow_tabular import inspect_design

    spec = profile("regression")
    source = observations()
    for payload in (
        source.replace(b",-25,", b",nan,", 1),
        source.replace(b"0,1990-01-01T00:00:00Z,-25", b"0,1991-01-01T00:00:00Z,-25", 1),
    ):
        with pytest.raises(ValueError):
            inspect_design(spec, payload)
    with pytest.raises(ValueError):
        inspect_design(
            spec.model_copy(update={"data": spec.data.model_copy(update={"target": "load"})}),
            source,
        )
