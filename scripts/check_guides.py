"""Exercise reviewed onboarding commands offline in both existing installation sets."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from scripts.check_enhancement import artifacts
from scripts.verify_install import ROOT, WORKFLOW_PACKAGES

GUIDES = {
    ROOT / "docs/workflow.md": "fbc97dc15b8391fd1447abac867c9698e7be339109ad21edeb1a1e2c341d77ae",
    ROOT / "docs/lab.md": "fd8135f42a913e057bb5e6403a0dc9dfd21ecfdbfbe5244ae60b8c00f22c31c4",
    ROOT / "docs/forecast.md": "2a6982475989154e2496d827f12a904e42385e0461c5cf3d5211084ab365b99f",
    ROOT / "docs/audit.md": "281b15c82955b569ac5025c8bbc77f6513937ab7f6818304388e595dfec52a08",
    ROOT / "README.md": "8ad00e5b17e4f1c768bc3a22051e6252927182556e0abe4df22711f70028cba0",
}
RESULT = "eca989ae037fd44be17a0d73303b9ceb09d41d6003d2e1fe3ddbd644ec35e482"
PREPARE = """import json
from pathlib import Path
from ml_delivery.assessment import example
plan, panel = example()
Path("plan.json").write_text(plan.model_dump_json(indent=2))
Path("panel.json").write_text(json.dumps([row.model_dump() for row in panel]))
"""


def require(ok: bool, step: str) -> None:
    """Keep all checks active even under optimized Python."""
    if not ok:
        raise ValueError(f"Guide check failed at {step}")


def reviewed(source: str, expected: str) -> None:
    """Flag unreviewed changes. Never execute the extracted Markdown."""
    blocks = re.findall(r"^```sh\n(.*?)^```$", source, re.MULTILINE | re.DOTALL)
    require(hashlib.sha256("\0".join(blocks).encode()).hexdigest() == expected, "reviewed commands")


def check_count(stderr: str, expected: int) -> None:
    """Require exactly the expected installed walkthrough count and no skips."""
    require(
        bool(re.search(rf"Ran {expected} tests? in [0-9.]+s\s+OK\s*\Z", stderr)),
        "walkthrough count",
    )


def check_build(build: Path) -> None:
    """Require a matching local build. Verify the independent manifest separately."""
    inspection = json.loads((build / "inspection.json").read_bytes())
    revision = inspection.get("revision", "")
    require(bool(re.fullmatch("[a-f0-9]{40}", revision)), "build revision")
    result = subprocess.run(
        [
            "git",
            "diff",
            "--quiet",
            revision,
            "--",
            "packages",
            "uv.lock",
            "pyproject.toml",
            "scripts/verify_install.py",
        ],
        cwd=ROOT,
    )
    require(result.returncode == 0, "package source")
    for name, digest in artifacts(build, packages=WORKFLOW_PACKAGES).items():
        kind, file = name.split("/")
        require(inspection[kind][file] == digest, "artifact digest")


def run(cwd: Path, executable: Path, *args: str, code: int = 0) -> subprocess.CompletedProcess[str]:
    """Run a fixed argument list with private home and scratch space outside the checkout."""
    result = subprocess.run(
        [executable, *args],
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=480,
        env={
            "HOME": str(cwd),
            "TMPDIR": str(cwd),
            "PATH": "/usr/bin:/bin",
            "UV_OFFLINE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
    )
    require(
        result.returncode == code and not (code and result.stdout),
        f"{executable.name} {args[0]} exit {result.returncode}",
    )
    return result


def cli(cwd: Path, binary: Path, workspace: str, *args: str, code: int = 0) -> Any:
    """Require one JSON result on the expected channel, preserving warnings separately."""
    result = run(cwd, binary / "ml-delivery", "--workspace", workspace, *args, code=code)
    if not code and result.stderr:
        print(f"{args[0]} emitted {len(result.stderr.splitlines())} diagnostic lines", flush=True)
    return json.loads(result.stderr if code else result.stdout)


def workflow(cwd: Path, binary: Path) -> None:
    """Check the source guide in the local or a clean installed tabular environment."""
    w = "work/design"
    folder = Path(w) / "decisions/renewal-review"
    name = str(folder / "model.yaml")
    cli(cwd, binary, w, "init", "--example", "renewal-review", "--rows", "1500")
    prefix = ("workflow", "--json")
    saved = cli(
        cwd,
        binary,
        w,
        *prefix,
        "draft",
        "--template",
        "renewal",
        "--output",
        name,
        "--request-id",
        "example1",
    )
    for operation in ("validate", "preview", "check-data"):
        result = cli(cwd, binary, w, *prefix, operation, name)
        require(saved["config_id"] == result["config_id"], "workflow identity")
        if operation == "check-data":
            counts = result["details"]["split_counts"]
            require(
                result["data_valid"] is True
                and counts == dict(train=900, validation=300, audit=300, purged=0),
                "design partitions",
            )
        else:
            require(result["data_valid"] is None, "no data during preview")
    require((cwd / folder / "model.yaml").is_file(), "workflow saved")


# Run only fixed probes and repository-reviewed packaged notebooks. No Markdown execution.
_PROOF = """
import json
print(json.dumps(dict(
    receipt=confirmed.to_dict(),
    markdown=confirmed.report().markdown
)))
"""
_PYTHON = (
    """
import sys
from ml_delivery import Workflow
workspace, request, path = sys.argv[1:]
if path:
    design = Workflow.load(path, workspace=workspace)
    design.validate().require_valid()
    design.check_data().require_valid()
    design.run(request_id=request).require_success()
session = Workflow.open(workspace=workspace)
saved = session.status(request_id=request).require_success()
confirmed = session.verify(run_id=saved.require_run_id()).require_success()
"""
    + _PROOF
)

_KERNEL = """
import hashlib, json, os, sys
from pathlib import Path
from importlib.resources import files
from nbclient import NotebookClient
from nbformat import reads, v4, validate

name, expected, restart, proof = sys.argv[1:]
home = Path.cwd() / ".guide"
for key in ("IPYTHONDIR","JUPYTER_CONFIG_DIR","JUPYTER_DATA_DIR","JUPYTER_RUNTIME_DIR"):
    os.environ[key] = str(home / key)
os.environ["JUPYTER_PATH"] = os.environ["JUPYTER_DATA_DIR"]
directory = Path(os.environ["JUPYTER_PATH"]) / "kernels" / "guide"
directory.mkdir(exist_ok=True, parents=True)
(directory / "kernel.json").write_text(json.dumps(dict(
    argv=[sys.executable, "-I", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
    display_name="guide", language="python",
)))
raw = files("ml_delivery").joinpath("notebooks", name+".ipynb").read_bytes()
if hashlib.sha256(raw).hexdigest() != expected:
    raise ValueError("notebook differs from reviewed copy")
book = reads(raw.decode(),4)
validate(book)
if restart:
    book.cells = [c for c in book.cells if c.id == "reconnect"]
if not book.cells or any(c.get("outputs") or c.get("execution_count") for c in book.cells):
    raise ValueError("expected clear notebook")
book.cells.append(v4.new_code_cell(proof))
client = NotebookClient(book, kernel_name="guide", timeout=180, store_widget_state=False)
done = client.execute(cwd=str(Path.cwd()))
print(done.cells[-1].outputs[-1].text)
"""

# The fixture is synthetic. Compare opaque digests, never return private prediction rows.
_PANEL = """
import json, hashlib
from pathlib import Path
from ml_delivery.workflow_execution import _inventory, current
path = Path("work/renewal").absolute()
io, out = _inventory(path, current(path, request_id="renewal01"))
rows = json.loads(io.read("predictions.json", out.predictions))["rows"]
def digest(fields):
    values = [[r[k] for k in fields] for r in rows]
    return hashlib.sha256(json.dumps(values, allow_nan=False).encode()).hexdigest()
print(json.dumps(dict(membership=digest(("key","unit","partition")),
                      predictions=digest(("candidate","baseline")))))
"""


def _guide_reports(reports: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compare approved text after replacing only per-execution handles and wall times."""
    tokens = {}
    for name, item in reports.items():
        record = item["receipt"]
        for key in ("run_id", "analysis_id", "report_id"):
            tokens[record[key]] = f"<{name}.{key}>"
        # Only these two configs include freshly generated parent run IDs.
        if name in ("score01", "observe01"):
            tokens[record["config_id"]] = f"<{name}.config>"
    normalized = {}
    for name, item in reports.items():
        record = item["receipt"]
        text = item["markdown"]
        for key in ("run_id", "analysis_id", "report_id", "config_id"):
            require(record[key] in text, "report identity")
        for metric in record["details"]["metrics"]:
            interval = metric["uncertainty"]
            values = (
                metric["unit"],
                metric["direction"],
                metric["candidate"],
                metric["baseline"],
                metric["gain"],
                metric["minimum_gain"],
                interval["lower"],
                interval["upper"],
            )
            line = "| " + " | ".join("—" if x is None else str(x) for x in values) + " |"
            require(line in text.splitlines(), "reported metric and interval")
        # A serialized estimator's content address identifies the local artifact.
        # Compare all reported evidence; only replace that handle in its two fields.
        model = record["artifact_id"]
        require(bool(model) and f"- Model {model}" in text.splitlines(), "saved model identity")
        text = text.replace(f"- Model {model}\n", "- Model <artifact>\n").replace(
            f"- C05 · available · {model}\n", "- C05 · available · <artifact>\n"
        )
        for token, alias in tokens.items():
            text = text.replace(token, alias)
        text = re.sub(
            r"(?m)^(- Runtime [0-9a-f]{64}\. Elapsed(?: through scoring)?) [0-9.eE+-]+ seconds\.$",
            r"\1 <duration> seconds.",
            text,
        )
        normalized[name] = dict(
            markdown=text,
            metrics=record["details"]["metrics"],
            decision=record["decision"],
            counts=record["details"]["split_counts"],
        )
    return normalized


def workflow_guides(cwd: Path, binary: Path) -> dict[str, Any]:
    """Reopen one run across installed clients and recover it from a new kernel."""
    workflow(cwd, binary)
    project = cwd / "work/design/decisions/renewal-review"
    work = "work/renewal"
    prefix = ("workflow", "--json")

    def probe(source: str, *args: str) -> dict[str, Any]:
        return dict(json.loads(run(project, binary / "python", "-BI", "-c", source, *args).stdout))

    def notebook(name: str, *, restart: bool = False) -> dict[str, Any]:
        path = ROOT / "examples/notebooks" / f"{name}.ipynb"
        proof = _PROOF
        if name == "monitor":
            proof = (
                "confirmed = session.verify(run_id=saved.require_run_id()).require_success()\n"
                + proof
            )
        elif name == "start":
            proof = "import json\nprint(json.dumps(dict(config_id=saved.require_config_id())))"
        return probe(
            _KERNEL,
            name,
            hashlib.sha256(path.read_bytes()).hexdigest(),
            "yes" if restart else "",
            proof,
        )

    def command(*args: str, code: int = 0) -> dict[str, Any]:
        return dict(cli(project, binary, work, *prefix, *args, code=code))

    edit = notebook("start")
    result = command("run", "model.yaml", "--request-id", "renewal01")
    original = command("verify", "--run-id", result["run_id"])
    receipt = probe(_PYTHON, work, "renewal01", "model.yaml")
    require(receipt["receipt"] == original and notebook("renewal") == receipt, "renewal readback")
    require(
        command("preview", "revised.yaml", "--against", "model.yaml")["config_id"]
        == edit["config_id"],
        "saved edit",
    )
    conflict = command("run", "revised.yaml", "--request-id", "renewal01", code=2)
    require(conflict["code"] == "CONFLICT", "changed request")
    submit = ("submit", "revised.yaml", "--request-id", "job02")
    job = command(*submit)["job_id"]
    require(command(*submit)["job_id"] == job, "submission replay")
    command("worker", "--once")
    done = command("wait", "--job-id", job, "--timeout", "60")
    require(done["state"] == "succeeded" and done["config_id"] == edit["config_id"], "worker")
    require(done["run_id"] != original["run_id"], "distinct edited run")
    revised = probe(_PYTHON, work, "job02", "")
    require(revised["receipt"] == command("verify", "--run-id", done["run_id"]), "worker readback")
    reports = {"renewal01": receipt, "job02": revised}
    watch = notebook("monitor")
    for key in ("reference01", "score01", "observe01"):
        verified = probe(_PYTHON, "work/monitor", key, "")
        observed = cli(
            project,
            binary,
            "work/monitor",
            *prefix,
            "verify",
            "--run-id",
            verified["receipt"]["run_id"],
        )
        require(observed == verified["receipt"], "monitor ancestry")
        reports[key] = verified
        if key == "observe01":
            require(verified == watch, "monitor readback")
    panel = probe(_PANEL)
    for file in ("model.yaml", "example.csv"):
        (project / file).unlink()
    require(notebook("renewal", restart=True) == receipt, "fresh kernel recovery")
    require(command("verify", "--run-id", result["run_id"]) == original, "source-free recovery")
    return dict(
        **panel,
        counts=original["details"]["split_counts"],
        decision=original["decision"],
        shifts=watch["receipt"]["details"]["shifts"],
        monitor=watch["receipt"]["decision"],
        config=original["config_id"],
        reports=_guide_reports(reports),
    )


def compare_guides(direct: dict[str, Any], rebuilt: dict[str, Any]) -> None:
    """Across independent builds compare stable evidence, excluding new run identities."""
    for evidence in (direct, rebuilt):
        reports = evidence.get("reports", {})
        require(
            set(reports) == {"renewal01", "job02", "reference01", "score01", "observe01"}
            and all(item.get("markdown") and "metrics" in item for item in reports.values())
            and bool(reports["renewal01"]["metrics"]),
            "complete report evidence",
        )
    require(direct == rebuilt, "membership, prediction, decision and reporting parity")


def forecast(cwd: Path, binary: Path) -> None:
    """Exercise the small-panel refusal, both horizons, status and replay by saved ID."""
    w = "work/my-forecast"
    error = cli(
        cwd,
        binary,
        w,
        "forecast-demo",
        "--series",
        "2",
        "--windows",
        "2",
        "--horizon",
        "24",
        code=2,
    )
    require(
        error["code"] == "FORECAST_DEMO_TOO_SMALL" and not (cwd / w / "contracts").exists(),
        "forecast refusal",
    )
    expected = {"seasonal-naive", "autoets", "autoarima", "mlforecast-random-forest"}
    day = {}
    for horizon, prefix in [(24, "day-ahead"), (168, "week-ahead")]:
        results = cli(
            cwd,
            binary,
            w,
            "forecast-demo",
            "--series",
            "3",
            "--periods",
            "1008",
            "--horizon",
            str(horizon),
            "--run-prefix",
            prefix,
        )
        by_id = {r["algorithm_id"]: r for r in results}
        require(set(by_id) == expected and len(results) == len(expected), "forecast models")
        for item in results:
            gain = item["decision"]["gain"]
            require(
                (
                    gain["events"],
                    gain["units"],
                    item["prediction_rows"],
                    item["audit_rows_reserved"],
                )
                == (9 * horizon, 3, 9 * horizon, 3 * horizon),
                "forecast populations",
            )
            for field in ("warnings", "fit_warnings"):
                if item.get(field):
                    print(item["run_id"], field, len(item[field]), flush=True)
        if horizon == 24:
            day = by_id
    for algorithm, score, status in [
        ("autoets", 0.9984, "retain"),
        ("autoarima", 0.6807, "eligible"),
        ("mlforecast-random-forest", 0.3237, "eligible"),
    ]:
        record = day[algorithm]
        require(
            round(record["candidate"]["score"], 4) == score
            and round(record["baseline"]["score"], 4) == 0.9969
            and record["decision"]["status"] == status,
            algorithm,
        )
    key = "day-ahead-autoets"
    state = cli(cwd, binary, w, "status", "--run-id", key)
    require(state["state"] == "succeeded" and state["attempts"] == 1, "forecast status")
    replay = cli(
        cwd,
        binary,
        w,
        "forecast-run",
        "--snapshot",
        "synthetic-panel-v1-3-1008-7-db",
        "--model",
        f"{w}/contracts/{key}.model.json",
        "--policy",
        f"{w}/contracts/electricity-forecast-accuracy-v1.policy.json",
        "--run-id",
        key,
        "--audit-steps",
        "24",
    )
    require(replay == day["autoets"], "forecast replay")


def recovery(cwd: Path, binary: Path) -> None:
    """Remove only the disposable export and verify recovery in a fresh process."""
    review = cwd / "review"
    review.mkdir()
    run(review, binary / "python", "-BI", "-c", PREPARE)
    plan = cli(review, binary, "trial", "freeze-plan", "--input", "plan.json")["plan"]
    report = cli(review, binary, "trial", "evaluate", "--plan", plan, "--panel", "panel.json")
    require(
        report["candidate"] == RESULT and report["assessment"]["plan_digest"] == plan,
        "assessment identity",
    )
    inspect = ("inspect", "--candidate", RESULT)
    require(cli(review, binary, "trial", *inspect) == report, "initial readback")
    text = run(
        review, binary / "ml-delivery", "--workspace", "trial", "report", "--candidate", RESULT
    ).stdout
    require("12 of 12" in text and "6 independent entities" in text and RESULT in text, "report")
    path = review / "trial/assessments/results" / RESULT
    original = path.read_bytes()
    path.unlink()
    error = cli(review, binary, "trial", *inspect, code=2)
    require(error["code"] == "IO_ERROR", "missing report")
    for _ in range(2):
        recovered = cli(review, binary, "trial", "recover-assessment", "--plan", plan)
        require(recovered == report and path.read_bytes() == original, "recovered bytes")
    require(cli(review, binary, "trial", *inspect) == report, "final readback")


def exercise(build: Path, mode: str) -> None:
    """Route each workflow to the installed environment with its required dependencies."""
    for profile, case, count in (("engine", "EngineExamples", 2), ("tabular", "ProfileExample", 1)):
        binary = build / f"{mode}-{profile}" / "bin"
        with TemporaryDirectory() as temp:
            tests = run(
                Path(temp), binary / "python", "-BI", str(ROOT / "tests/test_onboarding.py"), case
            )
            check_count(tests.stderr, count)
        print(mode, case, count, flush=True)
    with TemporaryDirectory() as temp:
        python = build / f"{mode}-engine/bin/python"
        result = run(Path(temp), python, "-BI", str(ROOT / "examples/compare_predictions.py"))
        expense = json.loads(result.stdout)
        require(
            expense["gain"] == 3 and expense["blockers"] == ["insufficient independent units"],
            "expense hold",
        )
    with TemporaryDirectory() as temp:
        binary = build / f"{mode}-tabular/bin"
        client = run(
            Path(temp),
            binary / "python",
            "-BI",
            str(ROOT / "tests/test_consumer_interfaces.py"),
            "bare",
        )
        require("requests extra" in client.stdout, "optional transport diagnostic")
        projected = json.loads(
            run(
                Path(temp),
                binary / "python",
                "-BI",
                str(ROOT / "examples/score_batch.py"),
                "--new-workspace",
                "scoring",
            ).stdout
        )
        require(projected["refused"] is True and projected["rows"] == 8, "feature drift")
        reopened = cli(
            Path(temp),
            binary,
            "scoring",
            "score-active",
            "--model-id",
            projected["model"],
            "--snapshot",
            projected["snapshot"],
            "--run-id",
            projected["batch"],
        )
        require(
            reopened["prediction_rows"] == 8
            and reopened["prediction_digest"] == projected["digest"],
            "reopened scoring batch",
        )
        model = cli(
            Path(temp),
            binary,
            "work/demo",
            "demo",
            "--algorithm",
            "logistic-regression",
            "--run-id",
            "first",
        )
        state = cli(Path(temp), binary, "work/demo", "status", "--run-id", "first")
        require(
            state["state"] == "succeeded" and model["decision"]["status"] == "eligible",
            "first model",
        )
    with TemporaryDirectory() as temp:
        recovery(Path(temp), binary)
    with TemporaryDirectory() as temp:
        workflow(Path(temp), binary)
    print(mode, "expense hold, first model and recovery passed", flush=True)
    with TemporaryDirectory() as temp:
        forecast(Path(temp), build / f"{mode}-forecast/bin")
    print(mode, "forecast and replay passed", flush=True)


def main() -> None:
    """Use the trusted build from verify_install without rebuilding or executing Markdown."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    build = parser.parse_args().build.resolve(strict=True)
    for path, digest in GUIDES.items():
        reviewed(path.read_text(), digest)
    check_build(build)
    evidence = []
    for mode in ("direct", "rebuilt"):
        exercise(build, mode)
        with TemporaryDirectory() as temp:
            evidence.append(workflow_guides(Path(temp), build / f"{mode}-notebook/bin"))
        print(mode, "installed workflow guides passed", flush=True)
    compare_guides(*evidence)
    print("All installed guide checks passed")


if __name__ == "__main__":
    main()
