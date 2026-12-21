"""JSON validation and packaged JSON Schema inspection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from .model import ModelContract
from .serialization import CONTRACT_TYPES, load_contract, schema_document


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ml-contracts")
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser(
        "validate", help="validate a JSON contract; does not activate a model"
    )
    validate.add_argument("kind", choices=CONTRACT_TYPES)
    validate.add_argument("path", type=Path)
    schema = sub.add_parser("schema", help="print a packaged JSON Schema")
    schema.add_argument("kind", choices=CONTRACT_TYPES)
    args = parser.parse_args(argv)
    try:
        if args.command == "schema":
            print(schema_document(args.kind))
        else:
            value = load_contract(args.kind, args.path.read_bytes())
            output: dict[str, object] = {"valid": True, "kind": args.kind, "digest": value.digest()}
            if isinstance(value, ModelContract):
                output["activation_gaps"] = value.activation_gaps()
                output["activation_verified"] = False
            print(json.dumps(output))
    except ValidationError as error:
        if args.kind in {"workflow", "analysis"}:
            print(
                json.dumps({"valid": False, "error": f"check the {args.kind} schema and settings"}),
                file=sys.stderr,
            )
            return 1
        # Omit input payloads and exception context from validation diagnostics.
        print(
            json.dumps(
                {
                    "valid": False,
                    "errors": error.errors(
                        include_input=False, include_context=False, include_url=False
                    ),
                }
            ),
            file=sys.stderr,
        )
        return 1
    except (OSError, ValueError) as error:
        message = str(error)
        if args.kind in {"workflow", "analysis"}:
            message = f"check {args.kind} file access and JSON format"
        elif args.kind == "simulation" and args.command == "schema":
            message = "cannot read packaged simulation schema, check the installation"
        elif args.kind == "simulation" and isinstance(error, OSError):
            message = "cannot read simulation input"
        print(json.dumps({"valid": False, "error": message}), file=sys.stderr)
        return 1
    return 0
