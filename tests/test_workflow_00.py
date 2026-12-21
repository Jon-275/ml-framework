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


def test_reject_changed_membership_and_missing_alias() -> None:
    """A plausible value under a new key and a removed alias must both fail."""
    from tests.test_workflow_baseline import assert_legacy, inventory, membership

    original = inventory()
    with pytest.raises(AssertionError):
        assert_legacy(original, {**original, "aliases": {}})
    with pytest.raises(AssertionError):
        assert_legacy(membership(["a", "b"]), membership(["a", "c"]))
