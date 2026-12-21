"""Human and machine views of the same workflow operations."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace

from ml_contracts.cli_convention import CLIError, EnvelopeArgumentParser

from .workflow import InspectionUnavailable, ProviderUnavailable, Receipt, Workflow
from .workflow_spec import MAX_BYTES, resolve


def add_workflow(sub: argparse._SubParsersAction[EnvelopeArgumentParser]) -> None:
    """Add a namespace without changing existing command signatures."""
    parser = sub.add_parser("workflow", help="design and check one workflow")
    parser.add_argument("--json", action="store_true", help="return workflow/response-1")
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
    draft = verbs.add_parser("draft", help="create a new private draft")
    group = draft.add_mutually_exclusive_group(required=True)
    group.add_argument("--template", choices=("renewal",), help="start with synthetic inputs")
    group.add_argument("--stdin-json", action="store_true", help="read one JSON mapping")
    draft.add_argument("--output", required=True, help="new local YAML or JSON file")
    draft.add_argument("--request-id", required=True, help="unique request within this directory")


def _call(args: argparse.Namespace) -> Receipt:
    """Execute exactly the selected operation through the same Python interface."""
    workspace = str(args.workspace)
    if args.operation == "draft":
        if args.stdin_json:
            data = resolve(sys.stdin.buffer.read(MAX_BYTES + 1), kind="json")
            workflow = Workflow.from_draft(data.document(), workspace=workspace)
        else:
            workflow = Workflow.draft(template=args.template, workspace=workspace)
        saved = workflow.export(args.output, request_id=args.request_id)
        return replace(saved, operation="draft")
    workflow = Workflow.load(args.path, workspace=workspace)
    if args.operation == "validate":
        return workflow.validate()
    if args.operation == "preview":
        return workflow.preview(against=args.against)
    if args.operation == "check-data":
        return workflow.check_data()
    raise ValueError("unknown operation")


def execute_workflow(args: argparse.Namespace) -> None:
    """Render the operation or return a private, actionable failure envelope."""
    try:
        result = _call(args)
    except ProviderUnavailable as exc:
        raise CLIError("PROVIDER_UNAVAILABLE", str(exc), field="model.implementation") from None
    except InspectionUnavailable as exc:
        raise CLIError("INSPECTION_UNAVAILABLE", str(exc), field="model.task") from None
    except (ValueError, OSError):
        raise CLIError(
            "WORKFLOW_INVALID",
            "Check the design, access and file identity before retrying.",
            field=args.operation,
        ) from None
    if args.json:
        print(json.dumps(result.to_dict(), allow_nan=False))
    else:
        print(result)
        print(f"Configuration {result.config_id}")
        if result.limitations:
            print("Limitations", ", ".join(result.limitations))
        details = result.details
        details.pop("provenance", None)
        print(json.dumps(details, indent=2))
