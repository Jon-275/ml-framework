"""Human and machine views of the same workflow operations."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import replace

from ml_adapters.workflow_ledger import RequestConflict
from ml_contracts.cli_convention import CLIError, EnvelopeArgumentParser

from .model_io import DraftAccess, DraftConflict
from .workflow import InspectionUnavailable, ProviderUnavailable, Receipt, Workflow
from .workflow_spec import MAX_BYTES, resolve


def add_workflow(sub: argparse._SubParsersAction[EnvelopeArgumentParser]) -> None:
    """Add a namespace without changing existing command signatures."""
    parser = sub.add_parser("workflow", help="design and check one workflow")
    parser.add_argument("--json", action="store_true", help="return workflow/response-1")
    parser.add_argument("--grant-ref", help="reference to an approved grant for submission")
    verbs = parser.add_subparsers(dest="operation", required=True)
    for name, help_text in (
        ("validate", "validate settings without reading data"),
        ("preview", "inspect settings or compare with another draft"),
        ("check-data", "inspect the authorized source without starting a run"),
    ):
        cmd = verbs.add_parser(name, help=help_text)
        cmd.add_argument("path", help="local YAML or JSON file")
        if name == "preview":
            cmd.add_argument("--against", help="a saved design name in the same directory")
    for verb in ("run", "submit"):
        cmd = verbs.add_parser(verb, help="execute a fixed local renewal design")
        cmd.add_argument("path", help="local workflow YAML or JSON file")
        cmd.add_argument(
            "--request-id", required=True, help="unique ID for this request and its retries"
        )
    schedule = verbs.add_parser(
        "schedule", help="register a daily workflow with operator permission"
    )
    schedule.add_argument("path", help="local workflow YAML or JSON file")
    schedule.add_argument(
        "--request-id", required=True, help="unique ID for this request and its retries"
    )
    stop = verbs.add_parser("stop-schedule", help="stop future scheduled submissions")
    stop.add_argument("--schedule-id", required=True, help="ID of the schedule to stop")
    stop.add_argument(
        "--request-id", required=True, help="unique ID for this request and its retries"
    )
    pair = verbs.add_parser("compare", help="compare saved validation panels")
    for arg in ("--run-id", "--against", "--request-id"):
        pair.add_argument(
            arg,
            required=True,
            help={
                "--run-id": "ID of the run to evaluate",
                "--against": "ID of the comparison run",
                "--request-id": "unique ID for this comparison",
            }[arg],
        )
    worker = verbs.add_parser("worker", help="serve the local queue until stopped")
    worker.add_argument("--once", action="store_true", help="process the queue once and exit")
    for verb in ("wait", "cancel", "retry"):
        cmd = verbs.add_parser(
            verb,
            help={
                "wait": "wait for a job to finish",
                "cancel": "request cancellation",
                "retry": "retry a saved run",
            }[verb],
        )
        cmd.add_argument(
            "--run-id" if verb == "retry" else "--job-id",
            required=True,
            help="saved run ID" if verb == "retry" else "accepted job ID",
        )
        if verb == "wait":
            cmd.add_argument("--timeout", type=int, default=600, help="maximum wait in seconds")
        else:
            cmd.add_argument(
                "--request-id", required=True, help="unique ID for this request and its retries"
            )
    status = verbs.add_parser("status", help="reopen one accepted request")
    match = status.add_mutually_exclusive_group(required=True)
    for flag in ("--request-id", "--job-id", "--run-id", "--schedule-id"):
        match.add_argument(flag, help="look up the saved " + flag[2:-3] + " by ID")
    for verb in ("verify", "inspect", "report"):
        cmd = verbs.add_parser(
            verb,
            help="check saved evidence"
            if verb != "report"
            else "publish a presentation from saved evidence",
        )
        cmd.add_argument("--run-id", required=True, help="ID of the saved run")
        if verb == "report":
            cmd.add_argument(
                "--request-id", required=True, help="unique ID for this request and its retries"
            )
    draft = verbs.add_parser("draft", help="create a new private draft")
    group = draft.add_mutually_exclusive_group(required=True)
    group.add_argument("--template", choices=("renewal",), help="start with synthetic inputs")
    group.add_argument("--stdin-json", action="store_true", help="read one JSON mapping")
    draft.add_argument("--output", required=True, help="new local YAML or JSON file")
    draft.add_argument("--request-id", required=True, help="unique request within this directory")


def _call(args: argparse.Namespace) -> Receipt:
    """Execute exactly the selected operation through the same Python interface."""
    workspace = str(args.workspace)
    session = Workflow.open(workspace=workspace)
    if args.operation == "compare":
        return session.compare(
            run_id=args.run_id, against=args.against, request_id=args.request_id
        ).require_success()
    if args.operation == "wait":
        return session.wait(job_id=args.job_id, timeout=args.timeout)
    if args.operation == "worker":
        return session.worker(once=args.once)
    if args.operation == "retry":
        return session.retry(run_id=args.run_id, request_id=args.request_id)
    if args.operation == "cancel":
        return session.cancel(job_id=args.job_id, request_id=args.request_id)
    if args.operation == "stop-schedule":
        return session.stop_schedule(schedule_id=args.schedule_id, request_id=args.request_id)
    if args.operation == "status":
        return session.status(
            request_id=args.request_id,
            job_id=args.job_id,
            run_id=args.run_id,
            schedule_id=args.schedule_id,
        )
    if args.operation == "verify":
        return session.verify(run_id=args.run_id)
    if args.operation == "inspect":
        return session.inspect(run_id=args.run_id)
    if args.operation == "report":
        return session.report(run_id=args.run_id, request_id=args.request_id)
    if args.operation == "draft":
        if args.stdin_json:
            data = resolve(sys.stdin.buffer.read(MAX_BYTES + 1), kind="json")
            workflow = Workflow.from_draft(data.document(), workspace=workspace)
        else:
            workflow = Workflow.draft(template=args.template, workspace=workspace)
        saved = workflow.export(args.output, request_id=args.request_id)
        return replace(saved, operation="draft")
    workflow = Workflow.load(args.path, workspace=workspace)
    if args.operation == "schedule":
        return workflow.schedule(request_id=args.request_id)
    if args.operation == "submit":
        from .workflow_execution import start

        return start(workflow, args.request_id, "submit", approval=args.grant_ref)
    if args.operation == "run":
        return workflow.run(request_id=args.request_id).require_success()
    if args.operation == "validate":
        return workflow.validate()
    if args.operation == "preview":
        return workflow.preview(against=args.against)
    if args.operation == "check-data":
        return workflow.check_data()
    raise ValueError("unknown operation")


def execute_workflow(args: argparse.Namespace) -> None:
    """Render the operation or return a private, actionable failure envelope."""
    request_id = getattr(args, "request_id", None)
    if request_id is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", request_id):
        raise CLIError("REQUEST_INVALID", "Choose a short request ID.", field="request_id")
    try:
        result = _call(args)
    except RequestConflict:
        raise CLIError(
            "CONFLICT",
            "Check the original request or choose a different request ID.",
            field="request_id",
            request_id=request_id,
        ) from None
    except DraftConflict:
        raise CLIError(
            "DRAFT_CONFLICT",
            "Check the saved request or choose an unused destination.",
            field="output",
            request_id=request_id,
        ) from None
    except DraftAccess:
        raise CLIError(
            "WORKFLOW_ACCESS",
            "Check the approved directory, file access and lock state.",
            field="path",
            request_id=request_id,
        ) from None
    except ProviderUnavailable as exc:
        raise CLIError("PROVIDER_UNAVAILABLE", str(exc), field="model.implementation") from None
    except InspectionUnavailable as exc:
        raise CLIError("INSPECTION_UNAVAILABLE", str(exc), field="model.task") from None
    except (LookupError, RuntimeError):
        raise CLIError(
            "EVIDENCE_UNAVAILABLE",
            "Check the workspace and request status before retrying.",
            field=args.operation,
            request_id=request_id,
        ) from None
    except PermissionError:
        raise CLIError(
            "WORKFLOW_ACCESS",
            "Check private workspace access and operator scope.",
            field=args.operation,
            request_id=request_id,
        ) from None
    except (ValueError, OSError):
        raise CLIError(
            "WORKFLOW_INVALID",
            "Check the design, access and file identity before retrying.",
            field=args.operation,
            request_id=request_id,
        ) from None
    if args.json:
        print(json.dumps(result.to_dict(), allow_nan=False))
    else:
        print(result)
        if result.request_id:
            print("Request", result.request_id)
        print(f"Configuration {result.config_id}")
        if result.limitations:
            print("Limitations", ", ".join(result.limitations))
        if result.run_id:
            print("Run", result.run_id)
        if result.schedule_id:
            print("Schedule", result.schedule_id)
        if result.job_id:
            print("Job", result.job_id)
        if result.decision:
            print(json.dumps(result.decision, indent=2))
        details = result.details
        details.pop("provenance", None)
        if result.operation == "check-data":
            details.pop("source_digest", None)
        print(json.dumps(details, indent=2))
