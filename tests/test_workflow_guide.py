"""Exercise the guide against the caller's environment without executing Markdown."""

import sys
from pathlib import Path


def test_walkthrough(tmp_path: Path) -> None:
    """Exercise approval and readback with an unused project."""
    from scripts.check_guides import GUIDES, reviewed, workflow

    page = Path(__file__).resolve().parents[1] / "docs/workflow.md"
    reviewed(page.read_text(), GUIDES[page])
    workflow(tmp_path, Path(sys.executable).parent)


def test_request_format(tmp_path: Path) -> None:
    """Empty IDs and unsupported spelling share the request failure class."""
    import json
    import subprocess

    for value in ("", "with space"):
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                "-m",
                "ml_delivery.cli",
                "--workspace",
                "unused",
                "workflow",
                "--json",
                "draft",
                "--template",
                "renewal",
                "--request-id",
                value,
                "--output",
                "model.yaml",
            ],
            cwd=tmp_path,
            capture_output=True,
        )
        assert proc.returncode == 2 and json.loads(proc.stderr)["code"] == "REQUEST_INVALID"
    assert not list(tmp_path.iterdir())
