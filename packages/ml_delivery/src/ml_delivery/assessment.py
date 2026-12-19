"""Offline, single-use audit of matched predictions on a predeclared population."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import stat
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
    "recover",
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
        if _read_seal(db, digest, plan) != (result_id, raw):
            raise ValueError("assessment seal readback failed")
    # Finish the seal before disclosing the first byte of a report. If publication
    # fails, these observations remain consumed and cannot be used for tuning.
    _save(root / "results" / result_id, data)
    return result


def _file(path: Path) -> bytes:
    """Read a regular export through one descriptor without following a final link."""
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("expected a regular audit file")
        return stream.read()


def _checked(raw: bytes, result_id: str) -> Assessment:
    """Check a report's typed identity separately from its byte checksum."""
    result = Assessment.model_validate_json(_json(raw))
    if result.digest() != result_id:
        raise ValueError("evidence digest mismatch")
    return result


def _seal(root: Path, plan_id: str) -> tuple[str, bytes | None]:
    """Read a complete seal in one snapshot. Only historical reports lack bytes."""
    plan = _read(root / "plans", plan_id, Plan)
    with closing(connect_sqlite(root / "audit.sqlite", read_only=True)) as db:
        db.execute("BEGIN")
        return _read_seal(db, plan_id, plan)


def _read_seal(db: sqlite3.Connection, plan_id: str, plan: Plan) -> tuple[str, bytes | None]:
    """Check the same identities before commit and during read-only recovery."""
    invalid = "assessment has no matching audit seal"
    version = db.execute("PRAGMA user_version").fetchone()[0]
    found = db.execute("SELECT DISTINCT result FROM claims WHERE plan=?", (plan_id,)).fetchall()
    if len(found) != 1:
        raise ValueError(invalid)
    result_id = TypeAdapter(Digest).validate_python(found[0][0])
    claims = db.execute(
        "SELECT member,plan,result FROM claims WHERE plan=? OR result=?", (plan_id, result_id)
    ).fetchall()
    expected = {(member, plan_id, result_id) for member in _members(plan)}
    if len(claims) != len(expected) or set(claims) != expected:
        raise ValueError(invalid)
    if version == 0:
        if db.execute(
            "SELECT 1 FROM sqlite_master WHERE name IN ('reports','historical_reports')"
        ).fetchone():
            raise ValueError(invalid)
        return result_id, None
    if version != 1:
        raise ValueError("unsupported audit database version")
    ids = (plan_id, result_id)
    historical = db.execute(
        "SELECT plan,result FROM historical_reports WHERE plan=? OR result=?", ids
    ).fetchall()
    stored = db.execute(
        "SELECT plan,result,body,checksum FROM reports WHERE plan=? OR result=?", ids
    ).fetchall()
    if historical == [ids] and not stored:
        return result_id, None
    if historical or len(stored) != 1 or stored[0][:2] != ids:
        raise ValueError(invalid)
    raw, checksum = stored[0][2:]
    if not isinstance(raw, bytes) or hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError(invalid)
    return result_id, raw


def inspect_result(workspace: Path, digest: str) -> Assessment:
    """Require the exact report sealed against every observation in the plan."""
    TypeAdapter(Digest).validate_python(digest)
    root = workspace / "assessments"
    raw = _file(root / "results" / digest)
    result = _checked(raw, digest)
    result_id, body = _seal(root, result.plan_digest)
    if result_id != digest or (body is not None and body != raw):
        raise ValueError("assessment has no matching audit seal")
    return result


def recover(workspace: Path, plan_id: str) -> Assessment:
    """Export a committed assessment from its frozen plan without scoring again."""
    root = workspace / "assessments"
    result_id, raw = _seal(root, plan_id)
    path = root / "results" / result_id
    if raw is None:
        # Old claims remain spent. Only their original export can be inspected.
        result = _checked(_file(path), result_id)
    else:
        result = _checked(raw, result_id)
    if result.plan_digest != plan_id:
        raise ValueError("assessment has no matching audit seal")
    if raw is not None:
        try:
            _save(path, raw.decode("utf-8"))
        except FileExistsError:
            if _file(path) != raw:
                raise ValueError("conflicting assessment export") from None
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
    elif args.command == "recover-assessment":
        result = recover(args.workspace, args.plan)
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
