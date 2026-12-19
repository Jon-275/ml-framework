"""Offline, single-use audit of matched predictions on a predeclared population."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile

from ml_contracts.base import Contract, Digest, canonical_digest
from ml_contracts.cli_convention import CLIError
from ml_contracts.sqlite import connect_sqlite
from ml_framework.assessment import Assessment, Member, Plan, Prediction, compare, example
from pydantic import TypeAdapter, ValidationError

__all__ = [
    "Assessment",
    "Member",
    "Plan",
    "Prediction",
    "audit_command",
    "compare",
    "evaluate",
    "example",
    "freeze",
    "inspect_result",
]


class _AmbiguousJSON(ValueError):
    """One object in the supplied document declares a field more than once."""


def _json(raw: bytes) -> bytes:
    """Reject ambiguous keys in every object before strict typed JSON loading."""

    def unique(items: list[tuple[str, object]]) -> dict[str, object]:
        """Reject duplicate keys before loading a typed document."""
        obj = dict(items)
        if len(obj) != len(items):
            raise _AmbiguousJSON("duplicate audit JSON key")
        return obj

    json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    return raw


def _save(path: Path, data: str) -> None:
    """Publish a complete record once, without replacing another worker's result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8") as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)


def freeze(workspace: Path, plan: Plan) -> str:
    """Persist a validated precommitment. Returning to the same plan is idempotent."""
    checked = Plan.model_validate(plan)
    digest = checked.digest()
    path = workspace / "assessments" / "plans" / digest
    try:
        _save(path, checked.model_dump_json())
    except FileExistsError:
        # End the exception chain before readback so verbose errors omit private paths.
        pass
    else:
        return digest
    _read(path.parent, digest, Plan)
    return digest


def _read[T: Contract](root: Path, digest: str, record: type[T]) -> T:
    """Read the exact typed document named by its digest."""
    TypeAdapter(Digest).validate_python(digest)
    obj = record.model_validate_json(_json((root / digest).read_bytes()))
    if obj.digest() != digest:
        raise ValueError("evidence digest mismatch")
    return obj


def _members(plan: Plan) -> set[str]:
    """Preserve the original claim encoding, including optional fractional seconds."""
    return {
        canonical_digest([entity, cutoff.isoformat(), outcome.isoformat()])
        for entity, cutoff, outcome in (member.observation() for member in plan.population)
    }


def _upgrade(db: sqlite3.Connection) -> None:
    """Upgrade inside the caller's write transaction without copying old exports."""
    if not db.in_transaction:
        raise RuntimeError("audit upgrade needs a transaction")
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version == 1:
        return
    if version != 0:
        raise ValueError("unsupported audit database version")
    db.execute("""CREATE TABLE IF NOT EXISTS claims(
                  member TEXT PRIMARY KEY, plan TEXT NOT NULL, result TEXT)""")
    db.execute("CREATE INDEX IF NOT EXISTS claims_by_plan ON claims(plan)")
    db.execute("CREATE INDEX IF NOT EXISTS claims_by_result ON claims(result)")
    # An explicit legacy list prevents a lost new body from looking like an old seal.
    db.execute("CREATE TABLE historical_reports(plan TEXT PRIMARY KEY, result TEXT NOT NULL)")
    db.execute("INSERT INTO historical_reports SELECT DISTINCT plan,result FROM claims")
    db.execute("""CREATE TABLE reports(
               plan TEXT PRIMARY KEY, result TEXT NOT NULL UNIQUE,
               body BLOB NOT NULL, checksum TEXT NOT NULL)""")
    db.execute("PRAGMA user_version=1")


def evaluate(workspace: Path, digest: str, rows: tuple[Prediction, ...]) -> Assessment:
    """Seal all observations and their result together, even across policy changes."""
    root = workspace / "assessments"
    plan = _read(root / "plans", digest, Plan)
    members = _members(plan)
    if (root / "consumed").exists():
        raise ValueError("Legacy audit claims present. Preserve this workspace for review.")
    with closing(connect_sqlite(root / "audit.sqlite", synchronous="FULL")) as db, db:
        db.execute("BEGIN IMMEDIATE")
        _upgrade(db)
        if db.execute(
            "SELECT 1 FROM reports WHERE plan=? UNION ALL "
            "SELECT 1 FROM historical_reports WHERE plan=? UNION ALL "
            "SELECT 1 FROM claims WHERE plan=? LIMIT 1",
            (digest, digest, digest),
        ).fetchone():
            raise ValueError("audit observations already consumed")
        try:
            db.executemany(
                "INSERT INTO claims(member,plan) VALUES(?,?)",
                ((member, digest) for member in members),
            )
        except sqlite3.IntegrityError as error:
            if error.sqlite_errorcode != sqlite3.SQLITE_CONSTRAINT_PRIMARYKEY:
                raise
            raise ValueError("audit observations already consumed") from None
        result = compare(plan, rows)
        result_id = result.digest()
        db.execute("UPDATE claims SET result=? WHERE plan=?", (result_id, digest))
        data = result.model_dump_json()
        raw = data.encode("utf-8")
        db.execute(
            "INSERT INTO reports VALUES(?,?,?,?)",
            (digest, result_id, raw, hashlib.sha256(raw).hexdigest()),
        )
    # Finish the seal before disclosing the first byte of a report. If publication
    # fails, these observations remain consumed and cannot be used for tuning.
    _save(root / "results" / result_id, data)
    return result


def inspect_result(workspace: Path, digest: str) -> Assessment:
    """Accept only the exact report sealed against every observation in the plan."""
    root = workspace / "assessments"
    result = _read(root / "results", digest, Assessment)
    plan = _read(root / "plans", result.plan_digest, Plan)
    with closing(connect_sqlite(root / "audit.sqlite", read_only=True)) as db:
        claimed = {
            row[0]
            for row in db.execute(
                "SELECT member FROM claims WHERE plan=? AND result=?", (result.plan_digest, digest)
            )
        }
    if claimed != _members(plan):
        raise ValueError("assessment has no matching audit seal")
    return result


def _command(args: argparse.Namespace) -> dict[str, object]:
    """Use the same offline assessment service for CLI and Python callers."""
    if args.command == "freeze-plan":
        return {
            "plan": freeze(args.workspace, Plan.model_validate_json(_json(args.input.read_bytes())))
        }
    if args.command == "evaluate":
        panel = TypeAdapter(tuple[Prediction, ...]).validate_json(_json(args.panel.read_bytes()))
        result = evaluate(args.workspace, args.plan, panel)
    else:
        result = inspect_result(args.workspace, args.candidate)
    return {"candidate": result.digest(), "assessment": result.model_dump(mode="json")}


def audit_command(args: argparse.Namespace) -> dict[str, object]:
    """Keep untrusted payloads and paths out of diagnostics, including verbose mode."""
    try:
        return _command(args)
    except (ValidationError, UnicodeError, json.JSONDecodeError, RecursionError, _AmbiguousJSON):
        raise CLIError("INVALID_INPUT", "Check audit JSON fields, types and identifiers.") from None
    except (OSError, sqlite3.Error):
        raise CLIError("IO_ERROR", "Check the audit files and workspace access.") from None
