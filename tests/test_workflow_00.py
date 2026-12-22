"""Protect the four existing analysis paths against accidental changes in interpretation."""

import json
from pathlib import Path

import pytest

GOLDEN = Path(__file__).parent / "fixtures/workflow/legacy.json"


def test_base(tmp_path: Path) -> None:
    """Compare frozen expectations to fresh receipts, never approve them during the test."""
    expected = json.loads(GOLDEN.read_bytes())
    from tests.test_workflow_baseline import assert_legacy, capture_legacy, inventory

    assert_legacy(expected["inventory"], inventory())
    for name in ("renewal", "expenses", "audit", "electricity"):
        assert_legacy(expected[name], capture_legacy(tmp_path, name))


def test_forecast_membership_uses_utc_instants() -> None:
    """The repeated local hour at the end of daylight saving time spans two instants."""
    import pandas as pd
    from tests.test_workflow_baseline import forecast_membership, membership

    expected = membership(["meter|2020-11-01T08:30:00+00:00|2020-11-01T09:30:00+00:00"])
    for zone in ("UTC", "America/Los_Angeles", "Asia/Kathmandu"):
        cutoff = pd.Timestamp("2020-11-01T08:30:00Z").tz_convert(zone)
        target = cutoff + pd.Timedelta(hours=1)
        rows = pd.DataFrame({"unique_id": ["meter"], "cutoff": [cutoff], "ds": [target]})
        assert forecast_membership(rows) == expected
        for field in ("cutoff", "ds"):
            changed = rows.copy()
            changed[field] += pd.Timedelta(seconds=1)
            assert forecast_membership(changed) != expected


def test_reject_changed_membership_and_missing_alias() -> None:
    """A plausible value under a new key and a removed alias must both fail."""
    from tests.test_workflow_baseline import assert_legacy, inventory, membership

    original = inventory()
    with pytest.raises(AssertionError):
        assert_legacy(original, {**original, "aliases": {}})
    with pytest.raises(AssertionError):
        assert_legacy(membership(["a", "b"]), membership(["a", "c"]))


def test_exact_policy() -> None:
    """A changed acceptance threshold cannot hide inside forecast error tolerance."""
    from tests.test_workflow_baseline import assert_legacy

    with pytest.raises(AssertionError):
        assert_legacy({"24": {"threshold": 0.05}}, {"24": {"threshold": 0.050000099}})


@pytest.mark.parametrize(
    "name", ["ml_delivery.intake.export_scores", "ml_delivery.brief.audit_brief"]
)
def test_keyword_callers(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A renamed positional parameter breaks existing keyword calls."""
    import inspect
    from importlib import import_module

    from tests.test_workflow_baseline import assert_legacy, inventory

    expected = json.loads(GOLDEN.read_bytes())["inventory"]
    module, attr = name.rsplit(".", 1)
    fn = getattr(import_module(module), attr)
    params = list(inspect.signature(fn).parameters.values())
    params[0] = params[0].replace(name="renamed")
    monkeypatch.setattr(fn, "__signature__", inspect.Signature(params), raising=False)
    with pytest.raises(AssertionError):
        assert_legacy(expected, inventory())
