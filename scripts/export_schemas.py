"""Export the structural schemas. Python validators enforce additional semantics."""

import argparse
import json
from pathlib import Path

from ml_contracts.cli import CONTRACT_TYPES


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = Path(__file__).resolve().parents[1] / "packages/ml_contracts/src/ml_contracts/schemas"
    output.mkdir(exist_ok=True)
    entries = [(output, name, model) for name, model in CONTRACT_TYPES.items()]
    for destination, name, model in entries:
        version = model.CURRENT_SCHEMA_VERSION
        document = model.model_json_schema()
        document["$schema"] = "https://json-schema.org/draft/2020-12/schema"
        document["$id"] = f"urn:ml-platform:contracts:{name}:{version}"
        text = json.dumps(document, indent=2, sort_keys=True) + "\n"
        path = destination / f"{name}-{version}.json"
        if args.check:
            if not path.exists() or path.read_text() != text:
                raise SystemExit(f"schema is stale: {path}")
        else:
            path.write_text(text)


if __name__ == "__main__":
    main()
