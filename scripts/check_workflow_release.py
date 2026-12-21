"""Reconcile the operator's separately reviewed release inventory without publishing.

Use an independently approved manifest digest and source revision. Reviewers must
validate the underlying reports before sign-off. This structural check cannot turn
a rehearsal into a live qualification or authorize distribution.
"""

import json
import re
from hashlib import sha256
from pathlib import Path

REQUIRED = frozenset(
    {
        "source",
        "direct",
        "rebuilt",
        "slim_report",
        "migration",
        "restore",
        "audit_spend",
        "decision_parity",
        "notebooks",
        "benchmark",
        "consumer",
        "codex",
        "claude",
        "app",
        "agy",
        "handoff",
        "claims",
        "core",
        "domain",
        "operations",
        "security",
        "documentation",
        "owner",
    }
)


def _unique(items: list[tuple[str, object]]) -> dict[str, object]:
    """Never let a duplicate approval overwrite a held result."""
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate review entry")
    return result


def blockers(folder: Path, raw: bytes, *, revision: str, approved: str) -> tuple[str, ...]:
    """Return all missing and unconfirmed proof names for this precise source."""
    if (
        not re.fullmatch("[a-f0-9]{40}", revision)
        or sha256(raw).hexdigest() != approved
        or folder.is_symlink()
    ):
        raise ValueError("check inventory authority")
    items = json.loads(raw, object_pairs_hook=_unique)
    if type(items) is not dict or items.keys() - REQUIRED:
        raise ValueError("unknown evidence")
    pending = set(REQUIRED)
    for name, row in items.items():
        if type(row) is not dict or row.keys() != {"revision", "reviewer", "result", "evidence"}:
            continue
        digest = row["evidence"]
        if (
            row["result"] != "confirmed"
            or row["revision"] != revision
            or type(row["reviewer"]) is not str
            or not row["reviewer"].strip()
            or type(digest) is not str
            or not re.fullmatch("[a-f0-9]{64}", digest)
        ):
            continue
        path = folder / digest
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            continue
        with path.open("rb") as stream:
            actual = sha256()
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                actual.update(chunk)
        if actual.hexdigest() == digest:
            pending.remove(name)
    return tuple(sorted(pending))
