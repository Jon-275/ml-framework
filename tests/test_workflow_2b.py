"""Run the shipped renewal notebook in disposable kernels and reconnect from disk."""

import json
import os
import subprocess
import sys
from collections.abc import Callable
from importlib.resources import files
from pathlib import Path
from typing import Any

import pytest
from ml_delivery import Workflow
from ml_delivery.intake_example import init_decision
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError
from nbformat import NotebookNode, reads, validate

BOOK = Path(__file__).parents[1] / "examples/notebooks/renewal.ipynb"
WORK = "work/renewal"


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Use the test interpreter and ephemeral Jupyter settings."""
    for key in ("IPYTHONDIR", "JUPYTER_CONFIG_DIR", "JUPYTER_DATA_DIR", "JUPYTER_RUNTIME_DIR"):
        monkeypatch.setenv(key, str(tmp_path / key))
    monkeypatch.setenv("JUPYTER_PATH", os.environ["JUPYTER_DATA_DIR"])
    kernel = Path(os.environ["JUPYTER_DATA_DIR"]) / "kernels" / "isolated"
    kernel.mkdir(parents=True)
    (kernel / "kernel.json").write_text(
        json.dumps(
            dict(
                argv=[sys.executable, "-I", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                display_name="isolated",
                language="python",
            )
        )
    )
    root = tmp_path / "project"
    init_decision(root, rows=1500)
    Workflow.draft(template="renewal", workspace=WORK).export(
        str(root / "model.yaml"), request_id="starter"
    )
    return root


def book() -> NotebookNode:
    """Load only cleared cells from the distributed resource."""
    assert (
        BOOK.read_bytes() == files("ml_delivery").joinpath("notebooks/renewal.ipynb").read_bytes()
    )
    read: Callable[[str, int], NotebookNode] = reads
    nb = read(BOOK.read_text(), 4)
    validate(nb)
    for cell in nb.cells:
        assert not cell.metadata and not cell.get("attachments")
        if cell.cell_type == "code":
            assert cell.execution_count is None and not cell.outputs
    return nb


def run(project: Path, nb: NotebookNode) -> str:
    """Use a fresh kernel, then discard it to exercise durable identity."""
    executed = NotebookClient(
        nb, kernel_name="isolated", timeout=180, store_widget_state=False
    ).execute(cwd=str(project))
    return json.dumps([cell.outputs for cell in executed.cells if cell.cell_type == "code"])


def cli(project: Path, *args: str) -> dict[str, Any]:
    """Ask the installed CLI independently of notebook state."""
    raw = subprocess.check_output(
        [
            sys.executable,
            "-I",
            "-m",
            "ml_delivery.cli",
            "--workspace",
            WORK,
            "workflow",
            "--json",
            *args,
        ],
        cwd=project,
        timeout=180,
    )
    return dict(json.loads(raw))


def test_jup_run(project: Path) -> None:
    """Repeat local execution, check the saved edit and reconnect without source access."""
    nb = book()
    execute = next(c for c in nb.cells if c.id == "execute")
    execute.source += "\nfirst = result.require_run_id()\n" + execute.source
    execute.source += "\nassert result.require_run_id() == first"
    output = run(project, nb)
    saved = cli(project, "status", "--request-id", "renewal01")
    assert saved["state"] == "succeeded" and saved["run_id"] in output
    assert saved["report_id"] in output and saved["decision"]["verdict"] in output
    assert saved["details"]["split_counts"] == dict(train=900, validation=300, audit=300, purged=0)
    edit = cli(project, "preview", "revised.yaml", "--against", "model.yaml")
    assert edit["config_id"] in output
    assert edit["details"]["changes"] == [
        dict(path="model.parameters.max_iter", old=300, new=400, impact="training")
    ]
    reconnect = book()
    reconnect.cells = [c for c in reconnect.cells if c.id == "reconnect"]
    (project / "model.yaml").unlink()
    (project / "example.csv").unlink()
    assert saved["run_id"] in run(project, reconnect)


def test_submit_and_disconnect(project: Path) -> None:
    """The first kernel ends before a worker starts. CLI replay and recovery use one job."""
    nb = book()
    position = next(i for i, c in enumerate(nb.cells) if c.id == "execute")
    nb.cells = nb.cells[: position + 1]
    for cell in nb.cells:
        cell.source = cell.source.replace('choice = "local"', 'choice = "job"')
    output = run(project, nb)
    queued = cli(project, "submit", "model.yaml", "--request-id", "renewal01")
    assert queued["job_id"] in output and queued["state"] == "queued"
    waiting = cli(project, "wait", "--job-id", queued["job_id"], "--timeout", "0")
    assert waiting["timed_out"] and waiting["decision"] is None
    cli(project, "worker", "--once")
    known = cli(project, "status", "--job-id", queued["job_id"])
    assert known["state"] == "succeeded"
    recovery = book()
    recovery.cells = [c for c in recovery.cells if c.id == "reconnect"]
    assert known["run_id"] in run(project, recovery)


def test_stale_cell(project: Path) -> None:
    """Stop before a write on missing prerequisites or changed files."""
    nb = book()
    execute = next(c for c in nb.cells if c.id == "execute")
    partial = book()
    partial.cells = [execute]
    with pytest.raises(CellExecutionError, match="Run the preview and inspection"):
        run(project, partial)
    execute.source = (
        'Path("model.yaml").write_bytes(Path("model.yaml").read_bytes()+b" ")\n' + execute.source
    )
    with pytest.raises(CellExecutionError, match="Design changed"):
        run(project, nb)
    assert not (project / WORK).exists() and not (project / "revised.yaml").exists()
