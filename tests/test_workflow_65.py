"""Verify the claude observation boundary without invoking the client."""

from pathlib import Path

import pytest
from tests.test_workflow_64 import rehearsal, validate


def test_claude(tmp_path: Path) -> None:
    """Require separate sign-off for this client and its full lifecycle."""
    doc = rehearsal(tmp_path, "claude", "claude-4")
    validate(doc, tmp_path, "claude")
    for change in (dict(host="codex"), dict(revision="f" * 40), dict(model="unverified")):
        with pytest.raises(ValueError):
            validate(doc | change, tmp_path, "claude")
    with pytest.raises(ValueError):
        validate(doc | dict(cases=[]), tmp_path, "claude")
