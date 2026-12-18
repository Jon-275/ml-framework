"""Command registration for local file workflows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ml_contracts.cli_convention import CLIError, EnvelopeArgumentParser
from pydantic import ValidationError

from .intake import export_scores, freeze_data, init_decision, inspect_data, plan_decision

COMMANDS = {"init", "profile-data", "inspect-data", "freeze-data", "plan", "export-scores"}


def add_intake_commands(sub: argparse._SubParsersAction[EnvelopeArgumentParser]) -> None:
    """Add the local starter, review and export commands."""
    cmd = sub.add_parser("init", help="create a new example decision under WORKSPACE/decisions")
    cmd.add_argument("--example", required=True, choices=("renewal-review",), help="starter name")
    cmd.add_argument("--rows", type=int, default=10, help="synthetic records (10 to 10000)")
    for name, summary in (
        ("inspect-data", "check the file without saving any data"),
        ("freeze-data", "save an immutable snapshot after all checks pass"),
    ):
        cmd = sub.add_parser(name, help=summary)
        cmd.add_argument("--input", required=True, type=Path, help="UTF-8 CSV file")
        cmd.add_argument("--mapping", required=True, type=Path, help="field mapping JSON")
        if name == "freeze-data":
            cmd.add_argument("--snapshot", required=True, help="new or identical snapshot ID")
    cmd = sub.add_parser("profile-data", help="explore a frozen tabular training partition")
    cmd.add_argument("--snapshot", required=True, help="verified snapshot ID")
    cmd.add_argument(
        "--task", required=True, choices=("classification", "regression", "clustering")
    )
    cmd = sub.add_parser("plan", help="check a decision without scheduling or fitting")
    cmd.add_argument("--decision", required=True, type=Path, help="decision package directory")
    cmd = sub.add_parser("export-scores", help="export a complete offline classification batch")
    cmd.add_argument("--decision", required=True, type=Path, help="decision package directory")
    cmd.add_argument("--run-id", required=True, help="completed classification run")
    cmd.add_argument("--destination", required=True, type=Path, help="new directory for results")


def execute_intake(args: argparse.Namespace) -> None:
    """Return JSON only. Keep raw file values out of diagnostics."""
    output: object
    try:
        if args.command == "init":
            folder = args.workspace / "decisions" / args.example
            init_decision(folder, args.rows)
            output = {
                "decision": str(folder),
                "input": str(folder / "example.csv"),
                "mapping": str(folder / "fields.json"),
            }
        elif args.command == "profile-data":
            from ml_adapters.snapshots import SnapshotStore
            from ml_framework.profile import training_profile

            root = args.workspace / "snapshots"
            try:
                if not root.is_dir():
                    raise ValueError("no snapshots")
                manifest, frame = SnapshotStore(root).load(args.snapshot)
                output = training_profile(frame, manifest.spec, args.task)
            except (ValueError, OSError, OverflowError):
                raise CLIError(
                    "INVALID_INPUT", "Check the snapshot, split and tabular task."
                ) from None
        elif args.command == "plan":
            output = plan_decision(args.decision)
        elif args.command == "inspect-data":
            output = inspect_data(args.input, args.mapping)
        elif args.command == "freeze-data":
            output = freeze_data(
                args.workspace, args.input, args.mapping, args.snapshot
            ).model_dump(mode="json")
        elif args.command == "export-scores":
            output = export_scores(args.workspace, args.decision, args.run_id, args.destination)
        else:
            raise ValueError("unknown intake command")
    except FileExistsError:
        raise CLIError("IO_ERROR", "Choose a new directory. Nothing may be overwritten.") from None
    except ValidationError as error:
        # Unknown names and nested dictionary keys can themselves contain source values.
        problem = error.errors(include_input=False)[0]
        loc = problem["loc"]
        if problem["type"] == "extra_forbidden":
            loc = loc[:-1]
        field = str(loc[0]) if loc else "contract"
        raise CLIError(
            "INVALID_CONTRACT", "Check the contract field and type.", field=field or "contract"
        ) from None
    except json.JSONDecodeError:
        raise CLIError("INVALID_INPUT", "Correct the JSON syntax.") from None
    print(json.dumps(output, indent=2))
