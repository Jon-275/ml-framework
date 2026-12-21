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
from scripts.verify_install import ROOT

GUIDES = {
    ROOT / "docs/workflow.md": "0fdf7ffdc2b5f608c03248d3638611031d157b37379f0a3c94a58d07059c552c",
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
    for name, digest in artifacts(build).items():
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
    for mode in ("direct", "rebuilt"):
        exercise(build, mode)
    print("All installed guide checks passed")


if __name__ == "__main__":
    main()
