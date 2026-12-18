"""Independent checks of meter comparisons, time cutoffs, and withheld results."""

from datetime import timedelta
from pathlib import Path
from statistics import fmean

import pytest
from ml_delivery.demand_pilot import DemandPilot, run_pilot
from ml_delivery.forecast_demo import synthetic_panel


def test_hourly_forecast_values_and_scale() -> None:
    result = run_pilot(series=3)
    assert result.unit == "kW" and result.source == "synthetic"
    assert len(result.rows) == 3 * 24 * 3
    assert result.audit_rows_reserved == 3 * 24
    assert result.blockers == ()
    assert DemandPilot.model_validate_json(result.model_dump_json()) == result
    _, frame = synthetic_panel(3, 1008, 7)
    loads = frame[frame.series_id == "meter-000"].set_index("model_time").load_kw
    readings = [r for r in result.rows if r.entity == "meter-000"]
    for point in readings:
        assert point.candidate == loads[point.target_time - timedelta(hours=168)]
        assert point.reference == loads[point.target_time - timedelta(hours=24)]
        assert point.actual == loads[point.target_time]
        history = loads.loc[: point.forecast_origin].iloc[-672:]
        assert point.scale == pytest.approx(history.diff(24).abs().mean())
    meter = result.meters[0]
    assert meter.candidate_mae_kw == pytest.approx(
        fmean(abs(r.candidate - r.actual) for r in readings)
    )
    assert meter.reference_mase == pytest.approx(
        fmean(abs(r.reference - r.actual) / r.scale for r in readings)
    )


def test_future_observations_cannot_change_earlier_predictions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = run_pilot(series=2)
    spec, frame = synthetic_panel(2, 1008, 7)
    cutoff = before.rows[0].forecast_origin
    frame.loc[frame.model_time > cutoff, "load_kw"] += 17
    monkeypatch.setattr("ml_delivery.demand_pilot.synthetic_panel", lambda **kwargs: (spec, frame))
    after = run_pilot(series=2)
    assert after.source_digest != before.source_digest
    assert [
        (r.candidate, r.reference, r.scale) for r in after.rows if r.forecast_origin == cutoff
    ] == [(r.candidate, r.reference, r.scale) for r in before.rows if r.forecast_origin == cutoff]
    assert after.rows[0].actual != before.rows[0].actual


def test_untouched_audit_day(monkeypatch: pytest.MonkeyPatch) -> None:
    before = run_pilot(series=2)
    spec, frame = synthetic_panel(2, 1008, 7)
    frame.loc[frame.model_time > max(r.target_time for r in before.rows), "load_kw"] += 1000
    monkeypatch.setattr("ml_delivery.demand_pilot.synthetic_panel", lambda **kwargs: (spec, frame))
    after = run_pilot(series=2)
    assert after.rows == before.rows and after.meters == before.meters
    assert after.source_digest != before.source_digest


def test_one_long_series_is_one_meter() -> None:
    result = run_pilot(series=1, windows=7)
    assert len(result.rows) == 168
    assert result.blockers == ("insufficient_series",)
    with pytest.raises(ValueError):
        run_pilot(series=1, minimum_series=1)


def test_zero_scale_and_gaps(monkeypatch: pytest.MonkeyPatch) -> None:
    spec, frame = synthetic_panel(3, 1008, 7)
    frame.loc[frame.series_id == "meter-001", "load_kw"] = 0.0
    monkeypatch.setattr("ml_delivery.demand_pilot.synthetic_panel", lambda **kwargs: (spec, frame))
    result = run_pilot(series=3)
    assert result.excluded == ("meter-001",)
    assert set(result.blockers) == {"zero_scale", "insufficient_series"}
    frame.drop(index=7, inplace=True)
    with pytest.raises(ValueError, match="regular calendar"):
        run_pilot(series=3)


def test_reject_incomplete_grid_or_unknown_source(tmp_path: Path) -> None:
    result = run_pilot(series=2)
    payload = result.model_dump(mode="json")
    payload["rows"].pop()
    import json

    with pytest.raises(ValueError):
        DemandPilot.model_validate_json(json.dumps(payload))
    archive = tmp_path / "fake.zip"
    archive.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="source digest"):
        run_pilot(archive=archive, workspace=tmp_path / "trial")


def test_all_zero_scale_is_undefined(monkeypatch: pytest.MonkeyPatch) -> None:
    spec, frame = synthetic_panel(2, 1008, 7)
    frame["load_kw"] = 0.0
    monkeypatch.setattr("ml_delivery.demand_pilot.synthetic_panel", lambda **kwargs: (spec, frame))
    with pytest.raises(ValueError, match="zero MASE scale"):
        run_pilot(series=2)


def test_metric_changes_fail_on_reload() -> None:
    result = run_pilot(series=2)
    forged = result.meters[0].model_copy(update={"reference_mase": 1000.0})
    altered = result.model_copy(update={"meters": (forged, result.meters[1])})
    with pytest.raises(ValueError, match="Summary differs"):
        DemandPilot.model_validate_json(altered.model_dump_json())


def test_archive_validation_preserves_existing_workspace(tmp_path: Path) -> None:
    with pytest.raises(FileExistsError):
        run_pilot(archive=tmp_path / "fake", workspace=tmp_path)
    assert not list(tmp_path.iterdir())


def test_replay_verifies_every_identity() -> None:
    """A substituted digest can pass schema checks but must fail delivery verification."""
    from ml_delivery.demand_pilot import verify_pilot

    result = run_pilot(series=2, windows=2, minimum_series=2)
    verify_pilot(DemandPilot.model_validate_json(result.model_dump_json()))
    for name in (
        "source_digest",
        "panel_digest",
        "model_digest",
        "reference_digest",
        "policy_digest",
    ):
        changed = result.model_copy(update={name: "0" * 64})
        with pytest.raises(ValueError, match="replay"):
            verify_pilot(changed)


def test_replay_rejects_unverified_measurements(monkeypatch: pytest.MonkeyPatch) -> None:
    """Self-consistent summaries cannot replace source observations."""
    from ml_delivery.demand_pilot import verify_pilot

    spec, frame = synthetic_panel(2, 1008, 7)
    frame.loc[frame.index[-25], "load_kw"] += 17
    with monkeypatch.context() as patch:
        patch.setattr("ml_delivery.demand_pilot.synthetic_panel", lambda **kwargs: (spec, frame))
        changed = run_pilot(series=2)
    original = run_pilot(series=2)
    assert changed.rows != original.rows
    forged = changed.model_copy(
        update={
            "panel_digest": original.panel_digest,
            "source_digest": original.source_digest,
        }
    )
    with pytest.raises(ValueError, match="replay"):
        verify_pilot(forged)


def test_replay_requires_the_right_source(tmp_path: Path) -> None:
    """Never replace an unavailable archive with a synthetic input."""
    from ml_delivery.demand_pilot import verify_pilot

    pilot = run_pilot(series=1)
    fake = tmp_path / "wrong.zip"
    fake.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="archive"):
        verify_pilot(pilot, archive=fake)
    claimed = pilot.model_copy(update={"source": "uci-321"})
    with pytest.raises(ValueError, match="archive"):
        verify_pilot(claimed)
    with pytest.raises(ValueError, match="source digest"):
        verify_pilot(claimed, archive=fake)
    assert list(tmp_path.iterdir()) == [fake]


def test_weaker_coverage_rule_cannot_reuse_the_original_digest() -> None:
    """A changed policy cannot remove a blocker and still claim the old comparison."""
    original = run_pilot(series=2)
    assert original.blockers == ("insufficient_series",)
    changed = original.model_copy(update={"minimum_series": 2, "blockers": ()})
    with pytest.raises(ValueError, match="policy"):
        DemandPilot.model_validate_json(changed.model_dump_json())
