"""Local decision planning, file intake and offline classification export."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from datetime import datetime, timedelta
from decimal import Decimal, localcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import pandas as pd
from ml_adapters.batch_snapshots import stage_snapshot
from ml_adapters.control import RunJournal, coordinator_lock
from ml_adapters.predictions import PredictionStore
from ml_adapters.snapshots import SnapshotManifest, SnapshotStore
from ml_contracts import (
    DatasetSpec,
    ModelContract,
    PromotionPolicy,
    canonical_digest,
    load_contract,
)
from ml_contracts.base import ContractBase
from ml_contracts.csv_format import CSVTable, CSVValidationError, format_csv, parse_cell, parse_csv
from ml_contracts.features import FeatureSpec
from ml_contracts.intake import DecisionSpec, FieldMapping, OperationsSpec, OutputSpec
from ml_contracts.workflow import Calibration, Partition, WorkflowSpec
from ml_framework.coverage import MIN_SUPPORT, training_coverage
from ml_framework.data import (
    keys,
    normalize,
    row_key,
    scalar,
    scoring_spec,
    split_dataset,
)
from ml_framework.outputs import prediction_digest
from ml_framework.promotion_evidence import entity_keys
from ml_framework.reconciliation import BatchSource, Expectations, SourceDeclaration
from pydantic import JsonValue

from .intake_example import init_decision

if TYPE_CHECKING:
    from .runner import RunResult

__all__ = [
    "init_decision",
    "load_decision",
    "plan_decision",
    "freeze_batches",
    "freeze_data",
    "inspect_data",
    "inspect_rows",
    "Inspection",
    "export_scores",
]


@dataclass(frozen=True)
class DecisionPackage:
    """Verified local relationships. No operational authorization is implied."""

    decision: DecisionSpec
    output: OutputSpec
    operations: OperationsSpec
    mapping: FieldMapping
    models: tuple[ModelContract, ...]
    policies: tuple[PromotionPolicy, ...]


def _read[T: ContractBase](path: Path, kind: str, cls: type[T]) -> T:
    """Read strict JSON without guessing a record type."""
    record = load_contract(kind, path.read_bytes())
    if not isinstance(record, cls):
        raise ValueError("wrong record type")
    return record


def load_decision(directory: Path) -> DecisionPackage:
    """Load local JSON references without importing any estimator or plugin."""
    decision = _read(directory / "decision.json", "decision-spec", DecisionSpec)
    output = _read(directory / "output.json", "output-spec", OutputSpec)
    operations = _read(directory / "operations.json", "operations-spec", OperationsSpec)
    mapping = _read(directory / "fields.json", "field-mapping", FieldMapping)
    # Keep discovery lazy so earlier relationship errors still precede later file errors.
    pairs = (
        (
            _read(directory / "models" / f"{name}.json", "model", ModelContract),
            _read(directory / "policies" / f"{name}.json", "policy", PromotionPolicy),
        )
        for name in decision.model_ids
    )
    return checked_decision(decision, output, operations, mapping, pairs)


def checked_decision(
    decision: DecisionSpec,
    output: OutputSpec,
    operations: OperationsSpec,
    mapping: FieldMapping,
    pairs: Iterable[tuple[ModelContract, PromotionPolicy]],
) -> DecisionPackage:
    """Require one matching model and policy per declared ID in decision order."""
    if (
        mapping.horizon_days != decision.horizon_days
        or output.primary_key != mapping.dataset.primary_key
    ):
        raise ValueError("decision horizon or output key differs from the mapping")
    models = []
    policies = []
    for name, (model, policy) in zip(decision.model_ids, pairs, strict=True):
        if (
            model.model_id != name
            or model.dataset.digest() != mapping.dataset.digest()
            or policy.model_id != name
            or policy.task != model.algorithm.task
            or model.promotion_policy_ref != policy.policy_id
        ):
            raise ValueError("model, dataset and policy references must agree")
        models.append(model)
        policies.append(policy)
    return DecisionPackage(decision, output, operations, mapping, tuple(models), tuple(policies))


def plan_decision(directory: Path) -> dict[str, Any]:
    """Summarize local work and blockers. Never grant approval or submit a run."""
    p = load_decision(directory)
    blockers = p.operations.gaps()
    for model, policy in zip(p.models, p.policies, strict=True):
        blockers.extend(f"{model.model_id}: {gap}" for gap in model.activation_gaps())
        if policy.mode == "disabled" or policy.schema_version != policy.CURRENT_SCHEMA_VERSION:
            blockers.append(f"{model.model_id}: policy is disabled or outdated")
    blockers.extend(
        ["verify frozen input and evaluation", "obtain independent deployment approval"]
    )
    return {
        "decision_id": p.decision.decision_id,
        "intended_use": p.decision.intended_use,
        "decision_digest": p.decision.digest(),
        "mapping_digest": p.mapping.digest(),
        "output_digest": p.output.digest(),
        "operations_digest": p.operations.digest(),
        "model_digests": {m.model_id: m.digest() for m in p.models},
        "policy_digests": {policy.model_id: policy.digest() for policy in p.policies},
        "tasks": [
            {
                "model_id": m.model_id,
                "task": m.algorithm.task,
                "metric": policy.metric,
                "minimum_gain": policy.minimum_improvement,
                "baseline": m.baseline_artifact_ref,
            }
            for m, policy in zip(p.models, p.policies, strict=True)
        ],
        "dataset": p.mapping.dataset.dataset_id,
        "features": list(p.mapping.dataset.features),
        "expected_rows": p.mapping.expected_rows,
        "cutoff": p.mapping.cutoff.isoformat(),
        "primary_key": list(p.output.primary_key),
        "unit": p.output.unit,
        "horizon_days": p.decision.horizon_days,
        "destination": p.output.destination,
        "blockers": blockers,
        "authorized": False,
    }


def _instant(value: str) -> datetime:
    """Require explicit UTC without truncating sub-microsecond timestamps."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|\+00:00)", value):
        raise ValueError("use ISO 8601 UTC timestamps")
    return datetime.fromisoformat(value)


@dataclass(frozen=True)
class _Roster:
    """Retained provisional fit inputs and exact accounting after timestamp purges."""

    train: pd.DataFrame
    counts: dict[str, int]
    purges: dict[int, str]
    digest: str
    calibration: pd.DataFrame | None


class _InvalidCalibration(ValueError):
    """The requested development tail cannot support calibration."""


def _renewal_roster(
    frame: pd.DataFrame,
    spec: DatasetSpec,
    maturities: dict[str, tuple[int, datetime]],
    gap_hours: int,
    calibration: Calibration | None,
) -> _Roster:
    """Choose whole temporal cutoffs first, then purge using observed UTC clocks."""
    time = spec.time_column
    if time is None:
        raise ValueError("renewal requires observation times")
    # A day is not necessarily one observation period. Preserve the legacy
    # fraction and tie rules but disable its period-count purge for this path.
    outer = scoring_spec(spec).model_copy(
        update={"split": spec.split.model_copy(update={"label_horizon": 0})}
    )
    split = split_dataset(frame, outer)
    stages = {"train": split.train}
    if calibration:
        # The splitter returns canonical key order, not chronological order.
        ordered = split.train.sort_values(time, kind="stable")
        cut = len(ordered) - calibration.rows
        if cut < 2 or ordered[time].iloc[cut - 1] == ordered[time].iloc[cut]:
            raise _InvalidCalibration
        stages = {"train": ordered.iloc[:cut], "calibration": ordered.iloc[cut:]}
    stages.update(validation=split.validation, audit=split.test)
    assignments: dict[str, JsonValue] = {}
    counts: dict[str, int] = {}
    purges: dict[int, str] = {}
    names = list(stages)
    for index, (name, part) in enumerate(stages.items()):
        members = keys(part, outer)
        late: set[str] = set()
        if name != "audit":
            boundary = stages[names[index + 1]][time].min().to_pydatetime()
            late = {
                key
                for key in members
                if (boundary - maturities[key][1]) // timedelta(hours=1) < gap_hours
            }
            for key in late:
                purges[maturities[key][0]] = f"{name}_label_too_late"
        remaining = part.loc[[key not in late for key in members]]
        if remaining.empty or (name == "train" and remaining[time].nunique() < 2):
            if calibration and name in ("train", "calibration"):
                raise _InvalidCalibration
            raise ValueError("insufficient temporal support")
        stages[name] = remaining
        counts[name] = len(remaining)
        assignments.update((key, "purged" if key in late else name) for key in members)
    counts["purged"] = len(purges)
    if assignments.keys() != maturities.keys() or sum(counts.values()) != len(maturities):
        raise ValueError("incomplete partition coverage")
    return _Roster(
        stages["train"],
        counts,
        purges,
        canonical_digest({"schema": "renewal-inspection/1", "roster": assignments}),
        stages.get("calibration"),
    )


def _check_calibration(
    roster: _Roster,
    table: CSVTable,
    mapping: FieldMapping,
    maturities: dict[str, tuple[int, datetime]],
    calibration: Calibration,
) -> None:
    """Count classes only for retained fit and calibration rows, never held-out labels."""
    target = mapping.dataset.target
    if target is None or roster.calibration is None:
        raise _InvalidCalibration
    source = next(f.source for f in mapping.fields if f.column == target)
    column = table.header.index(source)
    typed = FeatureSpec(name=target, dtype="integer")
    positions = {row: i for i, row in enumerate(table.row_numbers)}
    for part, required in ((roster.train, 1), (roster.calibration, calibration.minimum_per_class)):
        positives = sum(
            parse_cell(typed, table.rows[positions[maturities[key][0]]][column]) == 1
            for key in keys(part, mapping.dataset)
        )
        if min(positives, len(part) - positives) < required:
            raise _InvalidCalibration


@dataclass
class _Inspected:
    """Only the inspected, reconciled bytes can be submitted to SnapshotStore."""

    report: dict[str, Any]
    frame: pd.DataFrame
    timing_digest: str
    row_numbers: tuple[int, ...] = ()
    split: _Roster | None = None

    def read(self, spec: DatasetSpec) -> pd.DataFrame:
        """Expose the exact rows checked by this inspection."""
        if self.report["issues"]:
            raise ValueError("resolve all data issues before freezing")
        return normalize(self.frame, spec)


def _issue_counts(issues: list[dict[str, object]]) -> dict[str, int]:
    """Count listed findings once each. The truncation marker is metadata."""
    return dict(Counter(str(i["code"]) for i in issues if i["code"] != "CSV_TOO_MANY_ISSUES"))


def _inspect(source: Path, m: FieldMapping) -> _Inspected:
    """Keep file access in the legacy path adapter."""
    return _inspect_payload(source.read_bytes(), m)


def _inspect_payload(
    payload: bytes,
    m: FieldMapping,
    *,
    workflow: Partition | None = None,
    calibration: Calibration | None = None,
) -> _Inspected:
    """Check the same CSV controls for both routes. Workflow preview never returns labels."""
    spec = m.dataset
    columns = {c.name: c for c in spec.columns}
    rules = {c.name: FeatureSpec(name=c.name, dtype=c.dtype) for c in spec.columns}
    rules.update({f.name: f for f in spec.feature_specs()})
    required = (
        {f.source for f in m.fields}
        | {f.available_at for f in m.fields if f.available_at}
        | {m.mature_at}
    )
    issues: list[dict[str, object]] = []

    def issue(row: int, field: str, code: str, action: str) -> None:
        issues.append({"row": row, "field": field, "code": code, "action": action})

    try:
        table = parse_csv(payload, columns=sorted(required))
    except CSVValidationError as err:
        for problem in err.issues:
            issue(
                problem.row,
                str(problem.column) if problem.column is not None else "file",
                problem.code,
                "Correct the CSV layout or encoding.",
            )
        return _Inspected(
            {
                "input_rows": None,
                "valid_rows": 0,
                "rejected_rows": None,
                "unique_keys": None,
                "issues": issues,
                "issue_counts": _issue_counts(issues),
                "omitted_issues": err.omitted,
            },
            pd.DataFrame(),
            "",
        )
    seen: dict[str, int] = {}
    ambiguous: set[int] = set()
    entity_rows: dict[str, list[tuple[str, int]]] = {}
    rows = []
    timing = []
    maturities: dict[str, tuple[int, datetime]] = {}
    totals = {c.column: Decimal(0) for c in m.controls}
    for n, raw in zip(table.row_numbers, table.records(), strict=True):
        prior = len(issues)
        record: dict[str, object] = {}
        for f in m.fields:
            try:
                col = columns[f.column]
                rule = rules[f.column]
                value = parse_cell(rule, raw[f.source])
                if value is None:
                    if not col.nullable:
                        raise ValueError
                    record[f.column] = None
                elif col.dtype == "datetime":
                    record[f.column] = _instant(raw[f.source])
                else:
                    typed = rule.coerce(value)
                    if (
                        col.dtype == "integer"
                        and isinstance(typed, int)
                        and not -(2**63) <= typed < 2**63
                    ):
                        raise ValueError
                    if (
                        (
                            f.column in spec.primary_key
                            or (workflow and f.column in spec.entity_columns)
                        )
                        and isinstance(typed, str)
                        and not typed.strip()
                    ):
                        raise ValueError
                    if workflow is not None and f.column == spec.target:
                        if typed not in (0, 1):
                            raise ValueError
                    else:
                        record[f.column] = typed
                if f.column in totals:
                    if value is None:
                        raise ValueError
                    with localcontext() as ctx:
                        ctx.prec = 700
                        totals[f.column] += Decimal(raw[f.source])
            except (ValueError, OverflowError):
                issue(n, f.column, "invalid_value", f"Supply a valid {columns[f.column].dtype}.")
        if all(key in record for key in spec.primary_key):
            key = row_key(tuple(record[k] for k in spec.primary_key))
            if workflow and all(c in record for c in spec.entity_columns):
                entity = row_key(tuple(record[c] for c in spec.entity_columns))
                entity_rows.setdefault(entity, []).append((key, n))
            first = seen.setdefault(key, n)
            if first != n:
                if workflow is not None and first not in ambiguous:
                    # A duplicated key has no privileged first occurrence.
                    ambiguous.add(first)
                    issue(
                        first,
                        ",".join(spec.primary_key),
                        "duplicate_key",
                        "Reconcile the full key with the owner.",
                    )
                issue(
                    n,
                    ",".join(spec.primary_key),
                    "duplicate_key",
                    f"Compare with row {first}. Reconcile the full key with the owner.",
                )
                issues[-1]["first_row"] = first
        mature: datetime | None = None
        observed = record.get(spec.time_column or "")
        if isinstance(observed, datetime):
            if observed > m.cutoff:
                issue(n, spec.time_column or "", "future_row", "Check the observation cutoff.")
            for index, f in enumerate(m.fields):
                if f.available_at:
                    try:
                        if _instant(raw[f.available_at]) > observed:
                            issue(
                                n,
                                f.column,
                                "late_feature",
                                "Use a value known at observation time.",
                            )
                    except (ValueError, OverflowError):
                        issue(
                            n,
                            f"fields[{index}].available_at",
                            "invalid_time",
                            "Supply a UTC timestamp.",
                        )
            try:
                mature = _instant(raw[m.mature_at])
                if mature < observed + timedelta(days=m.horizon_days):
                    issue(
                        n,
                        "mature_at",
                        "immature_label",
                        "Wait for the full outcome horizon and verify the recorded maturity.",
                    )
                elif mature > m.cutoff:
                    issue(
                        n,
                        "mature_at",
                        "immature_label",
                        "Use a later approved cutoff once the outcome is final.",
                    )
            except (ValueError, OverflowError):
                issue(n, "mature_at", "invalid_time", "Supply a UTC timestamp.")
        if len(issues) == prior:
            if mature is None:
                raise ValueError("missing label maturity")
            maturities[key] = (n, mature)
            rows.append(record)
            if workflow is None:
                timing.append(row_key(tuple(raw[k] for k in sorted(required))))
    # A composite primary key does not grant permission to reuse an entity's history.
    for occurrences in entity_rows.values():
        if len({key for key, _ in occurrences}) > 1:
            for _, number in occurrences:
                issue(number, "entity", "repeated_entity", "Use one observation per entity.")
    if len(table) != m.expected_rows:
        issue(0, "expected_rows", "count_mismatch", "Reconcile the file with the owner count.")
    for c in m.controls:
        if totals[c.column] != Decimal(c.expected):
            issue(0, c.column, "total_mismatch", "Reconcile with the independent control total.")
    frame = pd.DataFrame(rows, dtype=object)
    eligible = len(table) - len({item["row"] for item in issues if item["row"]})
    roster = None
    # Never derive a split on a filtered subset. Wait for a complete file.
    if not issues and workflow is not None:
        try:
            roster = _renewal_roster(frame, spec, maturities, workflow.gap_hours, calibration)
            if calibration:
                _check_calibration(roster, table, m, maturities, calibration)
        except _InvalidCalibration:
            issue(
                0,
                "calibration",
                "invalid_calibration",
                "Reserve a separate mature tail with enough examples of both classes.",
            )
        except ValueError:
            issue(0, "split", "invalid_split", "Check split fractions, gap and distinct dates.")
    elif not issues and spec.split.strategy == "temporal" and spec.time_column:
        try:
            parts = split_dataset(frame, spec)
        except ValueError:
            issue(0, "split", "invalid_split", "Check split fractions, horizon and distinct dates.")
        else:
            for phase, part, following in (
                ("train", parts.train, parts.validation),
                ("validation", parts.validation, parts.test),
            ):
                boundary = following[spec.time_column].min().to_pydatetime()
                for source_key in keys(part, spec):
                    source_row, known = maturities[source_key]
                    if known > boundary:
                        eligible -= 1
                        issue(
                            source_row,
                            "mature_at",
                            f"{phase}_label_too_late",
                            "Increase the label purge or move the next split after maturity.",
                        )
    report = {
        "input_rows": len(table),
        "valid_rows": eligible,
        "rejected_rows": len(table) - eligible,
        "unique_keys": len(seen),
        "issue_counts": _issue_counts(issues),
        "omitted_issues": 0,
        "issues": issues,
    }
    return _Inspected(
        report,
        frame,
        canonical_digest([entry for entry in sorted(timing)]),
        tuple(table.row_numbers),
        roster,
    )


@dataclass(frozen=True)
class RowDisposition:
    """Private ordinal within the data records and its original CSV record number."""

    ordinal: int
    row: int
    status: Literal["accepted", "invalid", "excluded"]
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class Inspection:
    """Keep source ordinals and the revision watermark outside public report details."""

    data_valid: bool
    limitations: tuple[str, ...]
    ordinals: tuple[RowDisposition, ...] = dataclass_field(repr=False)
    watermark: str | None = dataclass_field(repr=False)
    _details: bytes = dataclass_field(repr=False)

    @property
    def details(self) -> dict[str, JsonValue]:
        """Return a new JSON projection on each read, without keys, values or outcomes."""
        result: dict[str, JsonValue] = json.loads(self._details)
        return result


def _training_summary(split: _Roster, mapping: FieldMapping, minimum: int) -> dict[str, Any]:
    """Expose only supported training coverage, never raw features, keys or labels."""
    train = split.train
    dataset = mapping.dataset
    identities = entity_keys(train, dataset.entity_columns)
    if not identities:
        raise ValueError("missing training entities")
    floor = max(MIN_SUPPORT, minimum)
    result: dict[str, Any] = {
        "partition": "train",
        "rows": len(train),
        "support_floor": floor,
        "coverage": None,
        "features": None,
    }
    if len(set(identities)) < floor:
        result["withheld"] = "low_training_support"
        return result
    result["features"] = [
        {"field": f"data.fields[{i}]", "constant": train[f.column].nunique() == 1}
        for i, f in enumerate(mapping.fields)
        if f.column in dataset.features
    ]
    months = training_coverage(train, dataset, identities, group_by=None)["months"]
    if months["status"] == "shown" and any(c["support"] < floor for c in months["cells"]):
        months = {"status": "withheld", "reason": "low_support"}
    result["coverage"] = months
    return result


def inspect_rows(payload: bytes, spec: WorkflowSpec) -> Inspection:
    """Inspect authorized renewal bytes without opening files, fitting or freezing data.

    Invalid data returns a report. An unsupported design raises ValueError. The
    provisional watermark binds one complete source and cannot advance a stream.
    """
    from .workflow_expansion import expand

    if not isinstance(payload, bytes):
        raise ValueError("provide the approved CSV bytes")
    mapping = expand(spec).mapping
    if not isinstance(spec.split, Partition):
        raise ValueError("expected renewal partitions")
    calibration = spec.calibration if isinstance(spec.calibration, Calibration) else None
    inspected = _inspect_payload(payload, mapping, workflow=spec.split, calibration=calibration)
    report = inspected.report
    problems = report["issues"]
    total = report["input_rows"]
    counts = report["issue_counts"]
    reasons: dict[int, set[str]] = {}
    actions: Counter[tuple[str, str]] = Counter()
    for item in problems:
        code = item["code"]
        if code == "CSV_TOO_MANY_ISSUES":
            continue
        if item["row"]:
            reasons.setdefault(item["row"], set()).add(code)
        actions[code, item["action"]] += 1
    purges = inspected.split.purges if inspected.split and not problems else {}
    ordinals = tuple(
        RowDisposition(
            index,
            row,
            "invalid" if row in reasons else "accepted",
            (purges[row],) if row in purges else tuple(sorted(reasons.get(row, set()))),
        )
        for index, row in enumerate(inspected.row_numbers, start=1)
    )
    rejected = sum(row.status == "invalid" for row in ordinals)
    accepted = len(ordinals) - rejected
    covered = total is not None and total == len(ordinals) == len(set(inspected.row_numbers))
    if total is not None and not covered:
        raise ValueError("incomplete ordinal coverage")
    limitations: list[str] = []
    if not covered:
        limitations.append("UNAVAILABLE_ROW_COVERAGE")
    if not mapping.controls:
        limitations.append("ROW_COUNT_ONLY")
    watermark = None
    profile = None
    partitions = None
    if not problems and covered:
        split = inspected.split
        if split is None:
            raise ValueError("missing provisional split")
        partitions = split.counts
        if sum(partitions.values()) != accepted:
            raise ValueError("partition counts do not match accepted records")
        profile = _training_summary(split, mapping, spec.output.min_cell)
        if profile.get("withheld") or profile["coverage"]["status"] == "withheld":
            limitations.append("TRAINING_COVERAGE_WITHHELD")
        watermark = canonical_digest(
            {
                "mapping": mapping.digest(),
                "payload": hashlib.sha256(payload).hexdigest(),
                "split": split.digest,
                "gap_hours": spec.split.gap_hours,
                "calibration": calibration.digest() if calibration else None,
                "rows": accepted,
            }
        )
    controls = {c.column for c in mapping.controls}
    incomplete = any(
        item["code"] == "invalid_value" and item["field"] in controls for item in problems
    )
    details = {
        "total": total,
        "accepted": accepted if covered else None,
        "rejected": rejected if covered else None,
        "excluded": 0 if covered else None,
        "field_mappings": [
            {"field": f"data.fields[{i}]", "role": f.role, "type": f.dtype}
            for i, f in enumerate(spec.data.fields)
        ],
        "exclusions": counts,
        "reconciliation": {
            **({"purges": dict(Counter(purges.values()))} if purges else {}),
            "ordinal_coverage": covered,
            "expected_rows": mapping.expected_rows,
            "count_matches": total == mapping.expected_rows if covered else None,
            "controls": len(mapping.controls),
            "totals_match": "total_mismatch" not in counts
            if covered and mapping.controls and not incomplete
            else None,
        },
        "training_profile": profile,
        "split_counts": partitions,
        "issues": [
            {"code": code, "count": count, "action": action}
            for (code, action), count in actions.items()
        ],
        "omitted_issues": report["omitted_issues"],
    }
    return Inspection(
        watermark is not None,
        tuple(limitations),
        ordinals,
        watermark,
        json.dumps(details, sort_keys=True, allow_nan=False).encode(),
    )


def inspect_data(source: Path, mapping: Path) -> dict[str, Any]:
    """Return counts and corrective actions without writing a workspace."""
    return _inspect(source, _read(mapping, "field-mapping", FieldMapping)).report


def freeze_batches(
    workspace: Path,
    source: BatchSource,
    declared: SourceDeclaration,
    expected: Expectations,
    snapshot_id: str,
    *,
    as_of: datetime,
    batch_size: int = 4096,
) -> SnapshotManifest:
    """Freeze a complete local source using private disk space and bounded row batches.

    Retry with the original ID and unchanged inputs. A ValueError requires checking
    the source or saved snapshot. This path does not verify mapped decision timing.
    """
    with coordinator_lock(workspace):
        return stage_snapshot(
            SnapshotStore(workspace / "snapshots"),
            source,
            declared,
            expected,
            snapshot_id,
            as_of=as_of,
            batch_size=batch_size,
        )


def freeze_data(workspace: Path, source: Path, mapping: Path, snapshot_id: str) -> SnapshotManifest:
    """Freeze validated records and bind mapping plus timing evidence to the snapshot."""
    m = _read(mapping, "field-mapping", FieldMapping)
    inspected = _inspect(source, m)
    if inspected.report["issues"]:
        raise ValueError("resolve all inspect-data issues before freezing")
    revision = f"csv-v1:{m.digest()}:{inspected.timing_digest}"
    if (mapping.parent / "decision.json").exists():
        package = load_decision(mapping.parent)
        if package.mapping.digest() != m.digest():
            raise ValueError("decision mapping differs from the inspected file")
        revision += f":{package.decision.digest()}:{package.output.digest()}"
    with coordinator_lock(workspace):
        return SnapshotStore(workspace / "snapshots").freeze(
            inspected,
            m.dataset,
            snapshot_id,
            source_version=m.source_version,
            preparation_revision=revision,
            as_of=m.cutoff,
        )


def _partitions(
    result: RunResult, frame: pd.DataFrame, spec: DatasetSpec
) -> tuple[dict[str, str], dict[str, int]]:
    """Replay the original split by full key, including excluded boundary rows."""
    from .runner import validation_panel

    split = split_dataset(frame, spec)
    panel = validation_panel(split, spec)
    if (
        split.digest != result.split_digest
        or len(split.train) != result.training_rows
        or len(split.validation) != result.validation_rows
        or len(split.test) != result.audit_rows_reserved
        or any(
            record.expected_rows != len(split.validation)
            or record.panel_digest != panel
            or record.run_id != result.run_id
            for record in (result.candidate, result.baseline)
        )
    ):
        raise ValueError("recorded split differs from the snapshot")
    membership = dict.fromkeys(keys(frame, spec), "purged")
    counts = {"purged": len(membership)}
    for name, part in (
        ("train", split.train),
        ("validation", split.validation),
        ("audit", split.test),
    ):
        counts[name] = len(part)
        counts["purged"] -= len(part)
        for key in keys(part, spec):
            if membership.get(key) != "purged":
                raise ValueError("invalid split membership")
            membership[key] = name
    return membership, counts


def _comparison(
    result: RunResult, policy: PromotionPolicy, counts: dict[str, int], horizon_days: int
) -> bytes:
    """Report the recorded comparison without interpreting historical units as accounts."""
    from ml_contracts import assess_candidate
    from ml_framework.evidence import describe_promotion

    decision = result.decision
    if (
        result.artifact_sha256 != decision.candidate_sha256
        or result.baseline_sha256 != decision.reference_sha256
        or result.validation_rows != result.candidate.expected_rows
    ):
        raise ValueError("recorded evaluation identities or counts differ")
    direction = "higher" if policy.direction == "maximize" else "lower"
    gain = decision.gain
    evidence = "The run has no recorded gain estimate or confidence bound."
    records = (policy, decision, result.candidate, result.baseline)
    if gain is None and any(r.schema_version != "0.1.0" for r in records):
        replay = assess_candidate(
            policy, result.candidate, result.baseline, decided_at=decision.decided_at
        )
        if replay != decision or result.usable_resamples not in (None, 0):
            raise ValueError("decision differs from the recorded evidence")
        if result.usable_resamples == 0:
            evidence += " No usable draws were recorded."
    if gain:
        usable = result.usable_resamples
        description = describe_promotion(
            policy,
            result.candidate,
            result.baseline,
            decision,
            usable=usable,
            horizon_days=horizon_days,
        )
        detail = (
            "Usable and omitted counts unavailable."
            if usable is None
            else f"{usable} usable, {gain.resamples - usable} omitted."
        )
        evidence = (
            f"Weighting by {description.weight}. Gain is {description.direction}. "
            f"Score scale is {description.score_unit}. "
            f"Paired bootstrap, {description.interval}. "
            f"Recorded support was {gain.units} units and {gain.events} events. "
            "Events count the smaller class support across units. "
            "Omissions count undefined draws. The sampling unit was not recorded here. "
            "Check the original resampling method before treating units as distinct accounts. "
            f"Gain {gain.gain:.6g}, one-sided {100 * (1 - gain.alpha):.6g}% lower bound "
            f"{gain.lower_bound:.6g}. {gain.resamples} attempted resamples. {detail}"
        )
    action = {
        "better_candidate": "Check the business rule on independent held-out outcomes.",
        "insufficient_events": "Collect more independent events from both classes.",
        "insufficient_rows": "Collect more observations before comparing again.",
        "gain_not_significant": "Keep the current method until the gain is established.",
        "improvement_below_threshold": "Keep the current method until the gain meets policy.",
        "no_improvement": "Keep the current method.",
        "same_artifact": "Choose a distinct candidate.",
        "missing_gain_evidence": "Check the validation cohort and resampling settings.",
    }.get(decision.reason, "Review the policy and verify both evaluations before proceeding.")
    return (
        f"# Offline comparison for {result.run_id}\n\n"
        f"Decision {decision.status} ({decision.reason}). {action} "
        "No operational use is authorized.\n\n"
        f"{result.candidate.metric} on {result.validation_rows} validation rows "
        f"({direction} is better). Candidate {result.candidate.score:.6g}, "
        f"baseline {result.baseline.score:.6g}. "
        "The baseline assigns the training class frequency to every row. "
        f"Reference `{result.baseline_sha256}`. Horizon {horizon_days} days. "
        f"Minimum gain {policy.minimum_improvement:.6g}. {evidence}\n\n"
        f"The export contains {counts['train']} training, {counts['validation']} validation, "
        f"{counts['audit']} reserved audit and {counts['purged']} purged rows. "
        "Use only validation rows for this comparison. Keep audit outcomes sealed. "
        "Verify calibration separately before interpreting scores as probabilities.\n"
    ).encode()


def export_scores(
    workspace: Path, directory: Path, run_id: str, destination: Path
) -> dict[str, Any]:
    """Export one complete classification run for offline review only."""
    from .runner import RunResult

    p = load_decision(directory)
    with coordinator_lock(workspace):
        result = RunResult.model_validate_json(
            RunJournal(workspace / "control.sqlite").completed(run_id)
        )
        manifest, frame = SnapshotStore(workspace / "snapshots").load(result.snapshot.snapshot_id)
        model = next((m for m in p.models if m.model_id == result.model_id), None)
        policy = next((pol for pol in p.policies if pol.model_id == result.model_id), None)
        if (
            model is None
            or model.algorithm.task != "classification"
            or result.run_id != run_id
            or model.model_version != result.model_version
            or manifest.reference != result.snapshot
            or manifest.spec.digest() != p.mapping.dataset.digest()
            or result.logical_data_digest != manifest.logical_digest
            or result.candidate.digest() != result.decision.candidate_evaluation_digest
            or result.baseline.digest() != result.decision.reference_evaluation_digest
            or model.digest() != result.model_contract_digest
            or policy is None
            or result.decision.policy_digest != policy.digest()
            or p.output.unit != "score"
            or manifest.digest() != result.snapshot_manifest_digest
            or not re.fullmatch(
                f"csv-v1:{p.mapping.digest()}:[0-9a-f]{{64}}:{p.decision.digest()}:{p.output.digest()}",
                manifest.reference.preparation_revision,
            )
        ):
            raise ValueError("run does not match the decision, score unit or input mapping")
        scores = PredictionStore(workspace / "analytics.duckdb").read(
            result.model_id, result.model_version, run_id
        )
    expected = keys(frame, manifest.spec)
    if (
        len(scores) != len(expected)
        or set(scores.row_key) != set(expected)
        or len(scores) != result.prediction_rows
        or prediction_digest(scores) != result.prediction_digest
    ):
        raise ValueError("prediction rows differ from the recorded batch")
    time = manifest.spec.time_column
    if not time:
        raise ValueError("missing observation time")
    membership, counts = _partitions(result, frame, manifest.spec)
    by_key = dict(zip(scores.row_key, scores.probability, strict=True))
    records = [
        {
            "row_key": key,
            "observed_at": scalar(at),
            "horizon_days": p.decision.horizon_days,
            "score": by_key[key],
            "unit": p.output.unit,
            "run_id": run_id,
            "model_id": model.model_id,
            "model_version": model.model_version,
            "reason_code": "score_at_least_0.5" if by_key[key] >= 0.5 else "score_below_0.5",
            "partition": membership[key],
        }
        for key, at in zip(expected, frame[time], strict=True)
    ]
    content = format_csv(tuple(records[0]), records, spreadsheet_safe=True).encode("utf-8")
    comparison = _comparison(result, policy, counts, p.decision.horizon_days)
    summary = {
        "partitions": counts,
        "split_digest": result.split_digest,
        "rows": len(records),
        "run_id": run_id,
        "run_digest": result.digest(),
        "mapping_digest": p.mapping.digest(),
        "decision_digest": p.decision.digest(),
        "output_digest": p.output.digest(),
        "snapshot": result.snapshot.snapshot_id,
        "snapshot_digest": manifest.digest(),
        "prediction_digest": result.prediction_digest,
        "csv_sha256": hashlib.sha256(content).hexdigest(),
        "comparison_sha256": hashlib.sha256(comparison).hexdigest(),
        "authorized": False,
    }
    destination.mkdir(parents=True, exist_ok=False)
    for file, data in (("scores.csv", content), ("comparison.md", comparison)):
        path = destination / file
        with path.open("xb") as target:
            target.write(data)
        if path.read_bytes() != data:
            raise ValueError("saved export differs from the verified batch")
    with (destination / "manifest.json").open("x", encoding="utf-8") as target:
        target.write(json.dumps(summary, indent=2) + "\n")
    return summary
