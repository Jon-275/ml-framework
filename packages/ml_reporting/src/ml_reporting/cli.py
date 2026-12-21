"""Regenerate reports using an operator-pinned, separately provisioned aggregate projection.

The operator supplies ML_REPORT_GRANT and its independent ML_REPORT_GRANT_SHA256
through a trusted launch environment. A writable workspace cannot supply the pin.
The workspace argument is a selector, never a path to open.
"""

import json
import os
import time
from argparse import Namespace
from hashlib import sha256
from pathlib import Path
from typing import Any, NoReturn

from ml_contracts.cli_convention import EnvelopeArgumentParser, emit, make_envelope

from . import _local
from .io import ReportPorts
from .receipts import PresentationLedger
from .report import ModelReport


class _Parser(EnvelopeArgumentParser):
    """Never reflect malformed or private input into usage errors."""

    def error(self, message: str) -> NoReturn:
        """Emit the standard envelope without the argument text."""
        super().error("check the report arguments")


def _parse(raw: bytes) -> dict[str, Any]:
    """Refuse ambiguous input before selecting any approved resource."""

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        """Distinguish repeated metadata from a single attestation."""
        if len(pairs) != len(dict(pairs)):
            raise ValueError("duplicate key")
        return dict(pairs)

    value = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError("invalid metadata")
    return value


def _report(args: Namespace) -> dict[str, Any]:
    """Bind only the named run, immutable operator receipt and current output grant."""
    path = Path(os.environ["ML_REPORT_GRANT"])
    anchor = os.environ["ML_REPORT_GRANT_SHA256"]
    if not path.is_absolute() or path.name != "grant.json":
        raise PermissionError
    root = _local.Root(path.parent, lambda: True)
    with root.open() as fd:
        raw = _local.read(fd, "grant.json")
    if sha256(raw).hexdigest() != anchor:
        raise PermissionError
    grant = _parse(raw)
    if (
        grant.keys()
        != {
            "schema",
            "purpose",
            "workspace",
            "audience",
            "run_id",
            "analysis_id",
            "receipt",
            "output",
            "min_cell",
            "expiry",
            "revoked",
        }
        or grant["workspace"] != args.workspace
        or grant["run_id"] != args.run_id
        or grant["purpose"] != "report"
        or grant["schema"] != "grant/1"
        or grant["audience"] != "internal"
        or grant["revoked"] is not False
        or type(grant["expiry"]) is not int
        or type(grant["min_cell"]) is not int
        or grant["min_cell"] < 1
        or time.time() >= grant["expiry"]
    ):
        raise PermissionError
    output = Path(grant["output"])
    if (
        not output.is_absolute()
        or output.name != "presentations"
        or output.is_relative_to(path.parent)
        or path.parent.is_relative_to(output)
    ):
        raise PermissionError
    with root.open() as fd:
        receipt = _local.read(fd, "receipt.json")
    if sha256(receipt).hexdigest() != grant["receipt"]:
        raise PermissionError
    contents = _parse(receipt)
    digest = contents.pop("analysis")
    if contents != {
        k: grant[k] for k in ("workspace", "run_id", "analysis_id", "audience", "min_cell")
    }:
        raise PermissionError

    def current() -> bool:
        """Reconcile the grant, independent receipt and exact input before each effect."""
        with root.open() as source:
            return (
                time.time() < grant["expiry"]
                and _local.read(source, "grant.json") == raw
                and _local.read(source, "receipt.json") == receipt
                and sha256(_local.read(source, "analysis.json")).hexdigest() == digest
            )

    def read(pin: str) -> bytes:
        """No user-controlled file name or identifier reaches the filesystem."""
        if pin != digest or not current():
            raise PermissionError
        with root.open() as source:
            return _local.read(source, "analysis.json")

    ports = ReportPorts(read, PresentationLedger(output, current), ModelReport(grant["min_cell"]))
    record = ports.verified(digest, run_id=args.run_id)
    if record.analysis_id != grant["analysis_id"]:
        raise PermissionError
    result = ports.publish(digest, run_id=args.run_id, request_id=args.request_id)
    approved = ports.projection(digest, run_id=args.run_id)
    return dict(
        schema="workflow/response-1",
        operation="report",
        state="succeeded",
        evidence_status="verified",
        timed_out=False,
        request_id=args.request_id,
        config_id=record.reproduction.config,
        job_id=None,
        attempt_id=None,
        run_id=args.run_id,
        schedule_id=None,
        artifact_id=None,
        analysis_id=record.analysis_id,
        report_id=result.report_id,
        decision=approved["decision"],
        data_valid=None,
        limitations=[approved["decision"]["limitations"], approved["reproduction"]["usage"]],
        next_action=approved["decision"]["action"],
        details=dict(
            manifest_digest=result.manifest_digest,
            formats=["json", "markdown"],
            locators=list(result.locators),
        ),
    )


def main(argv: list[str] | None = None) -> int:
    """Provide one bounded report command, with no source, model or scheduling verbs."""
    parser = _Parser(prog="ml-reporting", allow_abbrev=False)
    parser.add_argument("--workspace", required=True)
    workflow = parser.add_subparsers(required=True).add_parser("workflow", allow_abbrev=False)
    workflow.add_argument("--json", action="store_true")
    report = workflow.add_subparsers(required=True).add_parser("report", allow_abbrev=False)
    report.add_argument("--run-id", required=True)
    report.add_argument("--request-id", required=True)
    args = parser.parse_args(argv)
    try:
        result = _report(args)
    except BlockingIOError:
        emit(make_envelope("BUSY", "Another report is being published. Retry the same request."))
        return 2
    except (OSError, KeyError, TypeError, ValueError, RecursionError, OverflowError):
        emit(make_envelope("REPORT_UNAVAILABLE", "Check the operator grant and verified evidence."))
        return 2
    if args.json:
        print(json.dumps(result, allow_nan=False))
    else:
        print("Verified", result["report_id"], result["decision"]["verdict"])
        decision = result["decision"]
        print(decision["summary"])
        print(decision["criteria"])
        for reason in (*decision["blockers"], *result["limitations"]):
            print(reason)
        print(result["next_action"])
        print(*result["details"]["locators"], sep="\n")
    return 0
