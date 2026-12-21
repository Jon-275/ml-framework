"""Verify the app observation boundary without invoking the client."""

from pathlib import Path

import pytest
from tests.test_workflow_64 import rehearsal, validate


def test_app(tmp_path: Path) -> None:
    """Require separate sign-off for this client and its full lifecycle."""
    doc = rehearsal(tmp_path, "app", "gemini-2")
    validate(doc, tmp_path, "app")
    for change in (dict(host="codex"), dict(revision="f" * 40), dict(model="unverified")):
        with pytest.raises(ValueError):
            validate(doc | change, tmp_path, "app")
    with pytest.raises(ValueError):
        validate(doc | dict(model="model-2"), tmp_path, "app")
    with pytest.raises(ValueError):
        validate(doc | dict(cases=[]), tmp_path, "app")
