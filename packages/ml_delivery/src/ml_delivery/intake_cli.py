"""Command registration for local file workflows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ml_contracts.cli_convention import CLIError, EnvelopeArgumentParser
from ml_contracts.intake import UnitMismatch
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
        "--task",
        required=True,
        help="task to profile the data for",
        choices=("classification", "regression", "clustering"),
    )
    cmd.add_argument(
        "--group-by",
        metavar="FEATURE",
        action="append",
        help="show training coverage for one non-key string or boolean feature",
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
            from ml_adapters.snapshots import SnapshotNotFoundError, SnapshotStore
            from ml_framework.coverage import InvalidGroup
            from ml_framework.profile import training_profile

            if args.group_by and len(args.group_by) != 1:
                raise CLIError("INVALID_INPUT", "Choose only one grouping feature.")
            root = args.workspace / "snapshots"
            try:
                manifest, frame = SnapshotStore(root, create=False).load(args.snapshot)
                output = training_profile(
                    frame,
                    manifest.spec,
                    args.task,
                    group_by=args.group_by[0] if args.group_by else None,
                )
            except SnapshotNotFoundError:
                # Use the private error envelope below, even in verbose mode.
                raise
            except InvalidGroup:
                raise CLIError(
                    "INVALID_INPUT",
                    InvalidGroup.message,
                    field="group_by",
                ) from None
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
        if args.command in {"inspect-data", "freeze-data"}:
            problems = error.errors(include_input=False)
            for item in problems:
                detail = (item.get("ctx") or {}).get("error")
                if isinstance(detail, UnitMismatch):
                    raise CLIError(
                        "INVALID_CONTRACT", str(detail), field=f"fields[{detail.positions[0]}].unit"
                    ) from None
            indices = tuple(
                loc[1]
                for item in problems
                if len(loc := item["loc"]) == 3
                and loc[0] == "fields"
                and isinstance(loc[1], int)
                and loc[2] == "unit"
            )
            if indices:
                raise CLIError(
                    "INVALID_CONTRACT",
                    str(UnitMismatch(indices)),
                    field=f"fields[{indices[0]}].unit",
                ) from None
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
    except CLIError:
        raise
    except Exception as error:
        if args.command not in {"inspect-data", "freeze-data", "profile-data"}:
            raise
        # The outer CLI prints a traceback for ordinary exceptions in verbose mode.
        from ml_adapters.snapshots import SnapshotNotFoundError

        if isinstance(error, SnapshotNotFoundError):
            raise CLIError(
                "SNAPSHOT_NOT_FOUND",
                "Check the snapshot ID and preserve any incomplete files for review.",
                field="snapshot",
            ) from None
        if isinstance(error, ImportError):
            raise CLIError(
                "MISSING_DEPENDENCY",
                "Check the installed packages and sync the locked environment.",
            ) from None
        if isinstance(error, OSError):
            raise CLIError(
                "IO_ERROR", "Check file locations, permissions and disk space."
            ) from None
        if isinstance(error, ValueError):
            raise CLIError(
                "INVALID_INPUT",
                "Check the mapping and inspect the source again. "
                "Use a new snapshot ID for changed data.",
            ) from None
        if isinstance(error, RuntimeError):
            raise CLIError(
                "OPERATION_BLOCKED", "Check the workspace and retry when idle."
            ) from None
        raise CLIError("INTERNAL_ERROR", "Stop and review the failed operation locally.") from None
    print(json.dumps(output, indent=2))
