"""Prepare two synthetic extracts for a private, facilitated first-run exercise."""

import argparse
import csv
import hashlib
import json
import random
import secrets
import sys
from pathlib import Path

from ml_delivery.intake import init_decision

_DOCUMENTS = ("decision", "operations", "fields", "output", "models/renewal", "policies/renewal")


def prepare(root: Path, seed: int) -> None:
    """Create a fresh exercise directory. Give only its participant folder to the analyst.

    Keep the template and key private. Never reuse an existing or interrupted directory.
    """
    root.mkdir(mode=0o700)
    template = root / "template"
    init_decision(template, rows=1600)
    packet = root / "participant"
    for name in _DOCUMENTS:
        target = packet / "renewal-review" / f"{name}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as output:
            output.write((template / f"{name}.json").read_bytes())

    rng = random.Random(seed)
    blocked = rng.choice(("A.csv", "B.csv"))
    with (template / "example.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    # Keep the original session control and the relationship between usage and outcome.
    pairs = [(row["Sessions"], row["Renewed"]) for row in rows]
    rng.shuffle(pairs)
    prefix = rng.getrandbits(48)
    for i, (row, pair) in enumerate(zip(rows, pairs, strict=True)):
        row["Account"] = f"sample-{prefix:012x}-{i:04d}"
        row["Sessions"], row["Renewed"] = pair
    changed = rng.choice([i for i, r in enumerate(rows) if 10 <= int(r["Sessions"]) < 99])
    for name in ("A.csv", "B.csv"):
        with (packet / name).open("x", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            for i, row in enumerate(rows):
                if name == blocked and i == changed:
                    row = dict(row, Sessions=str(int(row["Sessions"]) + 1))
                writer.writerow(row)
    files = {
        path.relative_to(packet).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in packet.rglob("*")
        if path.is_file()
    }
    with (root / "key.json").open("x", encoding="utf-8") as output:
        json.dump(
            {"seed": seed, "blocked": blocked, "files": files}, output, indent=2, sort_keys=True
        )


def main() -> int:
    """Choose a fresh assignment and keep the answer out of terminal output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        prepare(args.directory, secrets.randbits(64))
    except OSError:
        print(
            "Setup failed. Keep any partial files private and choose a new writable path.",
            file=sys.stderr,
        )
        return 2
    print("Ready. Provide a separate copy of the participant folder only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
