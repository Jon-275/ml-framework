"""Exercise a clean kernel without changing the user's notebook configuration."""

import json
import os
import subprocess
import sys
from collections.abc import Callable
from importlib.resources import files
from pathlib import Path

import pytest
from ml_delivery.intake_example import init_decision

START = Path(__file__).parents[1] / "examples/notebooks/start.ipynb"


def test_jupyter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run a published starter and independently reopen its result in the CLI."""
    from ml_delivery import Workflow

    assert START.read_bytes() == files("ml_delivery").joinpath("notebooks/start.ipynb").read_bytes()
    for key in ("IPYTHONDIR", "JUPYTER_CONFIG_DIR", "JUPYTER_DATA_DIR", "JUPYTER_RUNTIME_DIR"):
        monkeypatch.setenv(key, str(tmp_path / key))
    monkeypatch.setenv("JUPYTER_PATH", os.environ["JUPYTER_DATA_DIR"])
    kernel = Path(os.environ["JUPYTER_DATA_DIR"]) / "kernels" / "test-workflow"
    kernel.mkdir(parents=True)
    (kernel / "kernel.json").write_text(
        json.dumps(
            {
                "argv": [
                    sys.executable,
                    "-I",
                    "-m",
                    "ipykernel_launcher",
                    "-f",
                    "{connection_file}",
                ],
                "display_name": "isolated workflow",
                "language": "python",
            }
        )
    )
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError
    from nbformat import NotebookNode, reads, validate

    read_notebook: Callable[[str, int], NotebookNode] = reads

    project = tmp_path / "example"
    init_decision(project, rows=1500)
    original = Workflow.draft(template="renewal", workspace="work").export(
        str(project / "model.yaml"), request_id="start"
    )
    nb = read_notebook(START.read_text(), 4)
    validate(nb)
    for cell in nb.cells:
        assert not cell.metadata and not cell.get("attachments")
        if cell.cell_type == "code":
            assert cell.execution_count is None and cell.outputs == []
    before = sorted(project.iterdir())
    partial = read_notebook(START.read_text(), 4)
    partial.cells = [partial.cells[-1]]
    with pytest.raises(CellExecutionError, match="Run the preview and inspection cells first"):
        NotebookClient(partial, kernel_name="test-workflow", timeout=60).execute(cwd=str(project))
    assert sorted(project.iterdir()) == before
    executed = NotebookClient(nb, kernel_name="test-workflow", timeout=60).execute(cwd=str(project))
    assert all(
        cell.execution_count is not None for cell in executed.cells if cell.cell_type == "code"
    )
    saved = executed.cells[-1].outputs[-1].text.strip()
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "ml_delivery.cli",
            "--workspace",
            "work",
            "workflow",
            "--json",
            "preview",
            "revised.yaml",
            "--against",
            "model.yaml",
        ],
        cwd=project,
        capture_output=True,
        check=True,
    )
    preview = json.loads(result.stdout)
    assert preview["config_id"] == saved != original.require_config_id()
    assert preview["details"]["changes"] == [
        {"path": "model.parameters.max_iter", "old": 300, "new": 400, "impact": "training"}
    ]
    assert not (project / "work").exists()
    # Reuse identical design and input bytes in a different authorized project.
    alternate = tmp_path / "alternate"
    init_decision(alternate, rows=1500)
    (alternate / "model.yaml").write_bytes((project / "model.yaml").read_bytes())
    switched = read_notebook(START.read_text(), 4)
    switched.cells[-1].source = "import os\nos.chdir('../alternate')\n" + switched.cells[-1].source
    with pytest.raises(CellExecutionError, match="Project changed"):
        NotebookClient(switched, kernel_name="test-workflow", timeout=60).execute(cwd=str(project))
    assert not (alternate / "revised.yaml").exists()
    # Keep the same cwd inode while replacing the original pathname.
    renamed = read_notebook(START.read_text(), 4)
    renamed.cells[-1].source = (
        "project.rename('../moved')\nproject.mkdir()\n" + renamed.cells[-1].source
    )
    with pytest.raises(CellExecutionError, match="Project changed"):
        NotebookClient(renamed, kernel_name="test-workflow", timeout=60).execute(cwd=str(project))
    assert not list(project.iterdir())
