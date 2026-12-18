"""Offline, single-use audit of matched predictions on a predeclared population."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal, Self

import numpy as np
from ml_contracts.base import Contract, Digest, Identifier, PositiveInt, canonical_digest, distinct
from ml_contracts.cli_convention import CLIError
from ml_contracts.sqlite import connect_sqlite
from pydantic import AwareDatetime, Field, TypeAdapter, ValidationError, model_validator


class Member(Contract):
    """An expected observation. Availability must be known at prediction time."""

    key: Identifier
    entity: Identifier
    group: Identifier
    cutoff: AwareDatetime
    available: AwareDatetime
    outcome_at: AwareDatetime
    mature_at: AwareDatetime


class Plan(Contract):
    """Freeze the method, reference, input identity and required groups before fitting."""

    population: tuple[Member, ...]
    train_entities: tuple[Identifier, ...]
    evaluation_time: AwareDatetime
    split: Literal["entity", "temporal"]
    training_end: AwareDatetime
    metric: Literal["brier", "mae"]
    unit: Identifier
    model_digest: Digest
    reference_digest: Digest
    snapshot_digest: Digest
    required_groups: tuple[Identifier, ...]
    min_units: Annotated[int, Field(ge=2)]
    min_rows: PositiveInt
    min_group_units: PositiveInt
    gain_required: Annotated[float, Field(ge=0)]
    seed: Annotated[int, Field(ge=0)]
    draws: Annotated[int, Field(ge=500, le=10000)] = 1000

    @model_validator(mode="after")
    def check(self) -> Self:
        """Refuse invalid history, ambiguous keys and unavailable features."""
        if not self.population or not self.required_groups or not self.train_entities:
            raise ValueError("missing population, groups or training identities")
        distinct(tuple(m.key for m in self.population), "observation keys")
        distinct(self.required_groups, "groups")
        training = set(self.train_entities)
        for row in self.population:
            if self.split == "entity" and row.entity in training:
                raise ValueError("entity crosses a prohibited split")
            if not self.training_end <= row.cutoff or row.available > row.cutoff:
                raise ValueError("future data in audit features or training set")
            if not row.cutoff < row.outcome_at <= row.mature_at <= self.evaluation_time:
                raise ValueError("outcome window is invalid or immature")
        if self.metric == "brier" and self.unit != "probability":
            raise ValueError("Brier score requires probabilities")
        return self


class Prediction(Contract):
    """Candidate and reference must address exactly the same observation."""

    key: Identifier
    actual: float
    candidate: float
    reference: float


class Assessment(Contract):
    """Positive gain means the candidate reduced loss. No operational authority."""

    plan_digest: Digest
    panel_digest: Digest
    metric: Literal["brier", "mae"]
    unit: Identifier
    rows: PositiveInt
    units: PositiveInt
    groups: tuple[tuple[Identifier, int], ...]
    candidate_loss: float
    reference_loss: float
    gain: float
    lower_95: float
    blockers: tuple[str, ...]


class _AmbiguousJSON(ValueError):
    """One object in the supplied document declares a field more than once."""


def _json(raw: bytes) -> bytes:
    """Reject ambiguous keys in every object before strict typed JSON loading."""

    def unique(items: list[tuple[str, object]]) -> dict[str, object]:
        obj = dict(items)
        if len(obj) != len(items):
            raise _AmbiguousJSON("duplicate audit JSON key")
        return obj

    json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    return raw


def _save(path: Path, data: str) -> None:
    """Publish a complete record once, without replacing another worker's result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w") as tmp:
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
        if Plan.model_validate_json(_json(path.read_bytes())) != checked:
            raise ValueError("plan content changed") from None
    return digest


def _read[T: Contract](root: Path, digest: str, record: type[T]) -> T:
    TypeAdapter(Digest).validate_python(digest)
    obj = record.model_validate_json(_json((root / digest).read_bytes()))
    if obj.digest() != digest:
        raise ValueError("evidence digest mismatch")
    return obj


def compare(plan: Plan, rows: tuple[Prediction, ...]) -> Assessment:
    """Compare losses using equal entity weights and a paired entity bootstrap."""
    plan = Plan.model_validate(plan)
    values = {r.key: Prediction.model_validate(r) for r in rows}
    if len(rows) != len(values) or set(values) != {m.key for m in plan.population}:
        raise ValueError("audit rows must match the entire frozen panel exactly once")
    groups: dict[str, set[str]] = defaultdict(set)
    losses: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for member in plan.population:
        row = values[member.key]
        if plan.metric == "brier" and (
            row.actual not in (0, 1) or not 0 <= row.candidate <= 1 or not 0 <= row.reference <= 1
        ):
            raise ValueError("invalid label or probability")
        groups[member.group].add(member.entity)
        power = 2 if plan.metric == "brier" else 1
        losses[member.entity].append(
            (abs(row.candidate - row.actual) ** power, abs(row.reference - row.actual) ** power)
        )
    cand, ref = np.array([np.mean(losses[k], axis=0) for k in sorted(losses)]).T
    gain = ref - cand
    rng = np.random.default_rng(plan.seed)
    bounds = [float(rng.choice(gain, size=len(gain)).mean()) for _ in range(plan.draws)]
    lower = float(np.quantile(bounds, 0.05, method="lower"))
    blockers = []
    if len(rows) < plan.min_rows:
        blockers.append("insufficient rows")
    if len(losses) < plan.min_units:
        blockers.append("insufficient independent units")
    if plan.metric == "brier" and len({x.actual for x in rows}) < 2:
        blockers.append("only one class")
    for group in plan.required_groups:
        if len(groups[group]) < plan.min_group_units:
            blockers.append("insufficient group " + group)
    if lower <= 0 or lower < plan.gain_required:
        blockers.append("gain not established")
    return Assessment(
        plan_digest=plan.digest(),
        panel_digest=canonical_digest({k: r.digest() for k, r in values.items()}),
        metric=plan.metric,
        unit=plan.unit,
        rows=len(rows),
        units=len(losses),
        groups=tuple((g, len(groups[g])) for g in sorted(groups)),
        candidate_loss=fmean(cand),
        reference_loss=fmean(ref),
        gain=fmean(gain),
        lower_95=lower,
        blockers=tuple(blockers),
    )


def _members(plan: Plan) -> set[str]:
    """Match observations across aliases, reordered rows and different policies."""
    keys = {
        canonical_digest(
            [
                m.entity,
                m.cutoff.astimezone(UTC).isoformat(),
                m.outcome_at.astimezone(UTC).isoformat(),
            ]
        )
        for m in plan.population
    }
    if len(keys) != len(plan.population):
        raise ValueError("duplicate entity, cutoff and outcome")
    return keys


def evaluate(workspace: Path, digest: str, rows: tuple[Prediction, ...]) -> Assessment:
    """Seal all observations and their result together, even across policy changes."""
    root = workspace / "assessments"
    plan = _read(root / "plans", digest, Plan)
    members = _members(plan)
    if (root / "consumed").exists():
        raise ValueError("Legacy audit claims present. Preserve this workspace for review.")
    with closing(connect_sqlite(root / "audit.sqlite", synchronous="FULL")) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS claims(
                      member TEXT PRIMARY KEY, plan TEXT NOT NULL, result TEXT)""")
        try:
            db.executemany(
                "INSERT INTO claims(member,plan) VALUES(?,?)",
                ((member, digest) for member in members),
            )
        except sqlite3.IntegrityError:
            raise ValueError("audit observations already consumed") from None
        result = compare(plan, rows)
        result_id = result.digest()
        db.execute("UPDATE claims SET result=? WHERE plan=?", (result_id, digest))
    # Finish the seal before disclosing the first byte of a report. If publication
    # fails, these observations remain consumed and cannot be used for tuning.
    _save(root / "results" / result_id, result.model_dump_json())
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


def example() -> tuple[Plan, tuple[Prediction, ...]]:
    """A small synthetic example with repeated observations per independent unit."""
    t = datetime(2025, 1, 1, tzinfo=UTC)
    members = tuple(
        Member(
            key=f"row{i}",
            entity=f"unit{i % 6}",
            group="all",
            cutoff=t,
            available=t,
            outcome_at=t + timedelta(days=i + 1),
            mature_at=t + timedelta(days=i + 2),
        )
        for i in range(12)
    )
    plan = Plan(
        population=members,
        train_entities=("previous",),
        split="entity",
        training_end=t,
        evaluation_time=t + timedelta(days=20),
        metric="brier",
        unit="probability",
        model_digest=canonical_digest("demo"),
        reference_digest=canonical_digest("base"),
        snapshot_digest=canonical_digest("fixture"),
        required_groups=("all",),
        min_units=5,
        min_rows=10,
        min_group_units=3,
        gain_required=0.01,
        seed=7,
    )
    return plan, tuple(
        Prediction(key=m.key, actual=float(i % 2), candidate=0.85 if i % 2 else 0.15, reference=0.5)
        for i, m in enumerate(members)
    )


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
