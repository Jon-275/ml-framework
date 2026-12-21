"""Exercise the full and slim installed readers in a disposable, private review case."""

import json
import os
import subprocess
import time
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/workflow/renewal-analysis.json"


def provision(folder: Path) -> tuple[dict[str, str], list[str]]:
    """Independently prepare synthetic operator approval and the corresponding pinned view."""
    data = folder / "workflow-data"
    root = folder / "approved"
    output = data / "presentations"
    for directory in (root, data, output):
        directory.mkdir(mode=0o700)
    record = json.loads(FIXTURE.read_bytes())
    raw = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    digest = sha256(raw).hexdigest()
    shared = dict(
        workspace="work/renewal",
        run_id=record["run_id"],
        analysis_id=record["analysis_id"],
        min_cell=5,
        audience="internal",
    )
    receipt = json.dumps(dict(**shared, analysis=digest)).encode()
    grant = json.dumps(
        dict(
            **shared,
            schema="grant/1",
            purpose="report",
            revoked=False,
            expiry=int(time.time()) + 600,
            receipt=sha256(receipt).hexdigest(),
            output=str(output),
        )
    ).encode()
    index = root / "grant.json"
    for path, payload in [
        (root / "analysis.json", raw),
        (root / "receipt.json", receipt),
        (index, grant),
        (data / (digest + "-analysis.json"), raw),
        (data / "claim", b"untouched"),
    ]:
        path.write_bytes(payload)
        path.chmod(0o400)
    return {"ML_REPORT_GRANT": str(index), "ML_REPORT_GRANT_SHA256": sha256(grant).hexdigest()}, [
        "--workspace",
        "work/renewal",
        "workflow",
        "--json",
        "report",
        "--run-id",
        record["run_id"],
        "--request-id",
        "render",
    ]


_WORKER = """
import sys, os, json, pathlib
from ml_delivery.model_io import bind_ports
from ml_reporting.receipts import PresentationLedger
data=pathlib.Path("workflow-data")
pin=next(data.glob("*-analysis.json")).name[:64]
io=bind_ports(data,authorize=lambda: True)
if sys.argv[1]=="kill":
    def pause(self,fd,doc):
        print("ready",flush=True)
        sys.stdin.readline()
    PresentationLedger._complete=pause
    io.publish(pin,run_id="fit",request_id="render")
    raise AssertionError("publication should have stopped")
assert io.report_lookup("render")[0]=="fit"
print(io.verify(pin,run_id="fit").manifest_digest)
"""
_GUARD = """
import sys,os,pathlib,importlib.util
if sys.argv.pop(1)=="isolated":
    for package in ("ml_framework","ml_delivery","ml_adapters","ml_http","numpy","sklearn","pandas"):
        assert importlib.util.find_spec(package) is None
def guard(event,args):
    if event=="import" and args[0].split(".")[0] in ("ml_framework","ml_delivery","ml_http","ml_adapters","numpy","sklearn","pandas"):
        raise AssertionError("training import")
    if event.startswith("socket."):
        raise AssertionError("network")
    if event=="open" and isinstance(args[0],str):
        leaf=pathlib.Path(args[0]).name
        if leaf.endswith((".csv","bundle.bin","predictions.json",".sqlite")) or leaf=="claim":
            raise AssertionError("private data")
sys.addaudithook(guard)
from ml_reporting.cli import main
sys.exit(main())
"""


def exercise(folder: Path, full: Path, slim: Path, *, isolated: bool) -> None:
    """Kill a publisher after rename. Verify one seal and matching restart across clients."""
    env, args = provision(folder)
    data = folder / "workflow-data"
    output = data / "presentations"
    slim_cmd = [str(slim), "-I", "-c", _GUARD, "isolated" if isolated else "source", *args]
    full_cmd = [str(full), "-I", "-c", _WORKER]
    environment = {**os.environ, **env}

    def invoke(expected: int) -> dict[str, object]:
        """Require the expected exit and exactly one bounded response."""
        result = subprocess.run(
            slim_cmd, cwd=folder, capture_output=True, text=True, env=environment, timeout=60
        )
        if result.returncode != expected or bool(result.stdout) == bool(result.stderr):
            raise ValueError("Unexpected reporting response: " + result.stderr[:500])
        body: dict[str, object] = json.loads(result.stdout if not expected else result.stderr)
        return body

    with subprocess.Popen(
        [*full_cmd, "kill"], cwd=folder, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as worker:
        try:
            import selectors

            with selectors.DefaultSelector() as selector:
                if worker.stdout is None:
                    raise ValueError("missing publisher pipe")
                selector.register(worker.stdout, selectors.EVENT_READ)
                if not selector.select(60) or worker.stdout.readline().strip() != "ready":
                    raise ValueError("publisher never reached completion")
            if invoke(2)["code"] != "BUSY":
                raise ValueError("competing writer did not observe the lock")
        finally:
            worker.kill()
            worker.wait(timeout=10)
    if list(output.glob("*.complete")):
        raise ValueError("unsealed output reported complete")
    result = invoke(0)
    if invoke(0) != result or len(list(output.glob("*.complete"))) != 1:
        raise ValueError("replay created another presentation")
    details = result["details"]
    actual = subprocess.check_output(
        [*full_cmd, "recover"], cwd=folder, text=True, timeout=60
    ).strip()
    if not isinstance(details, dict) or actual != details["manifest_digest"]:
        raise ValueError("different restart receipt")
    if isolated:
        executable = slim.parent / "ml-reporting"
        external = subprocess.check_output(
            [executable, *args], env=environment, cwd=folder, timeout=60
        )
        if json.loads(external) != result:
            raise ValueError("installed command disagrees")
    (manifest,) = output.glob("report-*/manifest.json")
    missing = manifest.rename(folder / "detached")
    invoke(2)
    missing.rename(manifest)
    path = folder / "approved/analysis.json"
    path.chmod(0o600)
    path.write_bytes(b"{}")
    invoke(2)
    if (data / "claim").read_bytes() != b"untouched":
        raise ValueError("report changed private state")


if __name__ == "__main__":
    import sys

    case, full_python, slim_python = map(Path, sys.argv[1:])
    exercise(case, full_python, slim_python, isolated=True)
