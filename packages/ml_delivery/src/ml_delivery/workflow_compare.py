"""Match frozen observations before comparing supplied or saved predictions."""

from __future__ import annotations

from datetime import datetime, timedelta
from hashlib import sha256
from typing import cast

from ml_contracts.analysis import (
    AnalysisRecord,
    Decision,
    Dispositions,
    Measures,
    MetricRecord,
    Module,
    Modules,
    Reproduction,
    Support,
    Uncertainty,
)
from ml_contracts.base import ContractBase, Digest, canonical_digest
from ml_contracts.csv_format import parse_csv
from ml_contracts.promotion import decide
from ml_contracts.workflow import Evaluation, Name, Pair, WorkflowSpec
from ml_framework.assessment import Member, Plan, Prediction, compare_panel
from ml_framework.supplied import AssignmentPair, ForecastPair, MatchedPanel, grid, partitions
from pydantic import TypeAdapter

from .intake import _instant

PAIRS = TypeAdapter(tuple[Prediction, ...])


def supplied(spec: WorkflowSpec, source: bytes) -> tuple[Plan, tuple[Prediction, ...]]:
    """Apply the declared physical bindings before accepting a supplied pair."""
    rule = spec.evaluation
    model = spec.model
    data = spec.data
    if not (
        isinstance(model, Pair)
        and isinstance(rule, Evaluation)
        and rule.primary in ("mae", "brier")
        and rule.weight == "entity"
        and rule.alpha == 0.05
        and rule.uncertainty == "paired_order"
        and isinstance(rule.seed, int)
        and rule.independent_unit == data.entity
        and rule.slices == ("all",)
        and not rule.secondary
        and data.mature_at
        and not data.totals
        and model.task in ("classification", "regression")
        and spec.mode == "compare"
    ):
        raise ValueError("expected a supplied business expense design")
    fields = {f.role: f for f in data.fields}
    if (
        set(fields) != {"key", "entity", "time", "target", "candidate", "reference"}
        or len(fields) != len(data.fields)
        or data.key != (fields["key"].column,)
        or any(
            fields[r].unit != spec.output.unit or fields[r].dtype != "float"
            for r in ("candidate", "reference")
        )
    ):
        raise ValueError("expected complete supplied pairs")
    clocks = {fields[r].available_at for r in ("candidate", "reference")}
    columns = {f.source for f in data.fields} | clocks | {data.mature_at}
    table = parse_csv(source, columns=sorted(columns))
    if len(table.rows) != data.expected_rows:
        raise ValueError("incomplete observation panel")
    members = []
    values = []
    for raw in table.records():
        row = {role: raw[f.source] for role, f in fields.items()}
        cutoff = _instant(row["time"])
        members.append(
            Member(
                key=row["key"],
                entity=row["entity"],
                group="all",
                cutoff=cutoff,
                available=max(_instant(raw[c]) for c in clocks),
                outcome_at=cutoff + timedelta(hours=spec.purpose.horizon_hours),
                mature_at=_instant(raw[data.mature_at]),
            )
        )
        if model.task == "classification" and (
            row["target"] not in ("0", "1")
            or any(not 0 <= float(row[k]) <= 1 for k in ("candidate", "reference"))
        ):
            raise ValueError("invalid binary observation")
        values.append(
            Prediction(
                key=row["key"],
                actual=float(row["target"]),
                candidate=float(row["candidate"]),
                reference=float(row["reference"]),
            )
        )
    plan = Plan(
        population=tuple(members),
        train_entities=model.train_entities,
        split="entity",
        training_end=model.training_end,
        evaluation_time=data.cutoff,
        metric=rule.primary,
        unit="probability" if rule.primary == "brier" else "usd",
        model_digest=canonical_digest(model.candidate),
        reference_digest=canonical_digest(model.reference),
        snapshot_digest=sha256(source).hexdigest(),
        required_groups=("all",),
        min_units=rule.min_units,
        min_rows=rule.min_rows,
        min_group_units=rule.min_group_units,
        gain_required=rule.minimum_improvement,
        seed=rule.seed,
        draws=rule.bootstrap_resamples,
    )
    return plan, tuple(values)


PANELS = TypeAdapter(tuple[Prediction, ...] | tuple[AssignmentPair, ...] | tuple[ForecastPair, ...])


def inspect_supplied(
    spec: WorkflowSpec, source: bytes
) -> tuple[
    Plan | MatchedPanel,
    tuple[Prediction, ...] | tuple[AssignmentPair, ...] | tuple[ForecastPair, ...],
]:
    """Reconcile keys, clocks, feature space and forecast scales before acceptance."""
    model, data = spec.model, spec.data
    if not isinstance(model, Pair):
        raise ValueError("expected a supplied comparison")
    if model.task in ("regression", "classification"):
        return supplied(spec, source)
    if data.totals or len(data.key) != 1:
        raise ValueError("expected a single immutable observation key")
    fields = {f.role: f for f in data.fields if f.role != "feature"}
    features = {f.column: f for f in data.fields if f.role == "feature"}
    if (
        len(fields) + len(features) != len(data.fields)
        or "key" not in fields
        or data.key != (fields["key"].column,)
    ):
        raise ValueError("expected one field per role")
    horizon = spec.purpose.horizon_hours
    if model.task == "forecasting":
        if (
            set(features) not in ({"lead"}, {"lead", "scale"})
            or (features["lead"].dtype, features["lead"].unit) != ("integer", "hours")
            or (
                "scale" in features
                and (features["scale"].dtype, features["scale"].unit) != ("float", "kW")
            )
        ):
            raise ValueError("expected hourly leads and optional frozen kW scale")
    elif any((f.dtype, f.unit) != ("float", "scaled") for f in features.values()):
        raise ValueError("expected the same frozen scaled features")
    clocks = {
        f.available_at for f in data.fields if f.role in ("feature", "candidate", "reference")
    }
    columns = {f.source for f in data.fields} | clocks
    if data.mature_at:
        columns.add(data.mature_at)
    table = parse_csv(source, columns=sorted(columns))
    if len(table.rows) != data.expected_rows:
        raise ValueError("incomplete supplied panel")
    assignments = []
    forecasts = []
    keys = set()
    entities = set()
    origins = set()
    scales: dict[tuple[str, datetime], float | None] = {}
    actuals: dict[tuple[str, datetime], float] = {}
    grid_keys = set()
    for raw in table.records():
        row = {role: raw[f.source] for role, f in fields.items()}
        key, entity = row["key"], row["entity"]
        origin = _instant(row["time"])
        if (
            key in keys
            or not model.training_end <= origin <= data.cutoff
            or any(_instant(raw[c]) > origin for c in clocks)
        ):
            raise ValueError("duplicate key or future input")
        keys.add(key)
        origins.add(origin)
        if model.task == "clustering":
            if entity in entities or entity in model.train_entities or len(origins) != 1:
                raise ValueError("expected one common held partition")
            assignments.append(
                AssignmentPair(
                    key=key,
                    entity=entity,
                    cutoff=origin,
                    candidate=row["candidate"],
                    reference=row["reference"],
                    coordinates=tuple(float(raw[f.source]) for f in features.values()),
                )
            )
        else:
            lead_text = raw[features["lead"].source]
            if (
                not lead_text.isascii()
                or not lead_text.isdigit()
                or not 1 <= int(lead_text) <= horizon
            ):
                raise ValueError("invalid lead")
            lead = int(lead_text)
            if (
                not data.mature_at
                or not origin + timedelta(hours=lead)
                <= _instant(raw[data.mature_at])
                <= data.cutoff
                or (entity, origin, lead) in grid_keys
            ):
                raise ValueError("duplicate or immature forecast")
            target = (entity, origin + timedelta(hours=lead))
            actual = float(row["target"])
            if actuals.setdefault(target, actual) != actual:
                raise ValueError("conflicting actual for one forecast target")
            grid_keys.add((entity, origin, lead))
            scale = None
            if "scale" in features:
                field = features["scale"]
                scale = float(raw[field.source])
                if scale < 0 or _instant(raw[field.available_at]) > model.training_end:
                    raise ValueError("invalid training scale")
            if scales.setdefault((entity, origin), scale) != scale:
                raise ValueError("inconsistent denominator")
            forecasts.append(
                ForecastPair(
                    key=key,
                    entity=entity,
                    cutoff=origin,
                    lead=lead,
                    candidate=float(row["candidate"]),
                    reference=float(row["reference"]),
                    actual=float(row["target"]),
                    scale=scale,
                )
            )
        entities.add(entity)
    if forecasts and len(forecasts) != len(entities) * len(origins) * horizon:
        raise ValueError("incomplete forecast grid")
    panel = MatchedPanel(
        config=spec.digest(),
        snapshot_digest=sha256(source).hexdigest(),
        population=tuple(assignments) if assignments else tuple(forecasts),
    )
    return panel, panel.population


def analysis(
    run: str, spec: WorkflowSpec, source: bytes, panel: bytes, runtime: str
) -> AnalysisRecord:
    """Use saved matched predictions. A gain with inadequate support stays blocked."""
    if spec.model.task in ("clustering", "forecasting"):
        return _descriptive(run, spec, source, panel, runtime)
    plan, rows = supplied(spec, source)
    if PAIRS.dump_json(rows) != panel:
        raise ValueError("saved panel differs from the inspected source")
    result = compare_panel(plan, PAIRS.validate_json(panel))
    rule = spec.evaluation
    if not isinstance(rule, Evaluation) or not isinstance(spec.model, Pair):
        raise ValueError("comparison rule required")
    binary = plan.metric == "brier"
    events = None
    if binary:
        identities = {m.key: m.entity for m in plan.population}
        events = min(
            len({identities[r.key] for r in rows if r.actual == label}) for label in (0, 1)
        )
    metric = MetricRecord(
        id=plan.metric,
        scope="Matched observations, equal weight per entity"
        if binary
        else "Matched observations, equal weight per business",
        source=result.panel_digest,
        status="available",
        reason="Paired result",
        unit=spec.output.unit,
        direction="minimize",
        candidate=result.candidate_loss,
        baseline=result.reference_loss,
        gain=result.gain,
        minimum_gain=plan.gain_required,
        support=Support(rows=result.rows, units=result.units, events=events, series=None, groups=1),
        uncertainty=Uncertainty(
            method="Paired entity bootstrap, lower order statistic",
            level=0.95,
            lower=result.lower_95,
            upper=None,
            seed=str(plan.seed),
            resample="entity" if binary else "business",
            attempted=plan.draws,
            usable=plan.draws,
            omitted=0,
        ),
    )
    evidence = Measures(
        panel_digest=result.panel_digest,
        rule_digest=rule.digest(),
        candidate_digest=plan.model_digest,
        reference_digest=plan.reference_digest,
        config_id=spec.digest(),
        metrics=(metric,),
        train=0,
        validation=result.rows,
        audit=0,
        purged=0,
    )
    decision = decide(
        evidence,
        rule,
        question=spec.purpose.question,
        owner=spec.purpose.reviewer,
        min_cell=spec.output.min_cell,
        reference_name=spec.model.reference if binary else None,
    )
    design = (
        "Matched binary probabilities, equally weighted by entity."
        if binary
        else "Matched USD estimates. Each business contributes one average loss."
    )
    note = (
        "A positive gain means lower Brier loss. No model was fitted."
        if binary
        else "A positive gain means lower absolute error. No model was fitted."
    )
    return _record(
        run,
        spec,
        plan,
        runtime,
        (metric,),
        decision,
        result.panel_digest,
        design,
        note,
        evidence.digest(),
    )


def _descriptive(
    run: str, spec: WorkflowSpec, source: bytes, panel: bytes, runtime: str
) -> AnalysisRecord:
    """Withhold unsupported metrics. A single grid or partition cannot establish stability."""
    match, rows = inspect_supplied(spec, source)
    rule = spec.evaluation
    if (
        not isinstance(match, MatchedPanel)
        or not isinstance(rule, Evaluation)
        or PANELS.dump_json(rows) != panel
    ):
        raise ValueError("saved comparison differs from frozen panel")
    digest = sha256(panel).hexdigest()
    if spec.model.task == "clustering":
        metrics = partitions(
            cast(tuple[AssignmentPair, ...], rows), rule, digest, min_cell=spec.output.min_cell
        )
        design = (
            "Partitions matched by observation key. Adjusted Rand agreement ignores label names."
        )
        note = "Check group support and common features before comparing separation."
    else:
        metrics = grid(cast(tuple[ForecastPair, ...], rows), rule, digest)
        design = f"Matched hourly leads 1 to {spec.purpose.horizon_hours}, equal weight per series."
        note = "Each series and origin requires a positive frozen training scale."
    primary = metrics[0]
    blockers = []
    if primary.status != "available":
        blockers.append(note)
    if (primary.support.units or 0) < max(
        rule.min_units, rule.min_group_units, spec.output.min_cell
    ) or len(rows) < rule.min_rows:
        blockers.append("The matched panel is too small for review.")
    decision = Decision(
        question=spec.purpose.question,
        verdict="blocked" if blockers else "unavailable",
        summary="Descriptive comparison only.",
        owner=spec.purpose.reviewer,
        action="Review the frozen panel and its coverage.",
        blockers=tuple(blockers),
        limitations=note,
        criteria="Independent evidence is required for a recommendation.",
    )
    return _record(run, spec, match, runtime, metrics, decision, digest, design, note)


def _record(
    run: str,
    spec: WorkflowSpec,
    plan: Plan | MatchedPanel,
    runtime: str,
    metrics: tuple[MetricRecord, ...],
    decision: Decision,
    panel_digest: str,
    design: str,
    note: str,
    evidence_id: str | None = None,
) -> AnalysisRecord:
    """Record the same verified source and private payload for replay across all tasks."""
    if not isinstance(spec.model, Pair):
        raise ValueError("missing pair identities")
    n = len(plan.population)
    skip = Module(status="inapplicable", detail="Supplied estimates only.")
    modules = Modules(
        C01=Module(status="available", detail=spec.digest()),
        C02=Module(status="available", detail=plan.snapshot_digest),
        C03=Module(status="available", detail=plan.digest()),
        C04=skip,
        C05=skip,
        C06=Module(status="available", detail=panel_digest),
        C07=Module(
            status="blocked" if decision.verdict == "blocked" else "available", detail="decision"
        ),
        C08=Module(status="available", detail=run),
        C09=skip,
        C10=skip,
        C11=skip,
        C12=skip,
    )
    return AnalysisRecord(
        schema_version="analysis.v1",
        analysis_id="a-"
        + canonical_digest([run, evidence_id or plan.digest(), decision.digest(), runtime]),
        run_id=run,
        task=spec.model.task,
        mode="compare",
        run_status="committed",
        decision=decision,
        data=Dispositions(
            design=f"{spec.model.candidate} against {spec.model.reference} "
            f"through {spec.data.cutoff.isoformat()}. "
            f"{design}",
            source=n,
            train=0,
            validation=n,
            audit=0,
            purged=0,
            excluded=0,
            rejected=0,
            score=0,
            delivered=n,
        ),
        metrics=metrics,
        diagnostics=(note,),
        modules=modules,
        reproduction=Reproduction(
            config=spec.digest(),
            input=plan.snapshot_digest,
            model=plan.digest(),
            runtime=runtime,
            inventory=(
                "source.csv",
                "config.json",
                "predictions.json",
                "analysis.json",
                "inventory.json",
            ),
            usage=spec.purpose.intended_use
            + ". Excluded uses include "
            + ", ".join(spec.purpose.excluded_uses),
        ),
    )


class SavedPair(ContractBase):
    """Private snapshots of both already verified prediction sets. Never estimator bytes."""

    run: Name
    against: Name
    candidate: Digest
    reference: Digest
    left: str
    right: str
    original: Digest
    counts: dict[str, int]


def rankings(run: str, spec: WorkflowSpec, source: bytes, runtime: str) -> AnalysisRecord:
    """Compare on the predeclared validation estimand, clearly naming the saved reference."""
    from ml_framework.assessment import compare_rankings

    saved = SavedPair.model_validate_json(source)
    rule = spec.evaluation
    if not isinstance(rule, Evaluation):
        raise ValueError("expected a paired evaluation")
    measures = compare_rankings(
        saved.left.encode(),
        saved.right.encode(),
        config_id=spec.digest(),
        candidate=saved.candidate,
        reference=saved.reference,
        rule=rule,
    )
    decision = decide(
        measures,
        rule,
        question="Does the first saved ranking improve on the second?",
        owner=spec.purpose.reviewer,
        min_cell=spec.output.min_cell,
        reference_name=f"saved ranking {saved.against}",
    )
    skip = Module(status="inapplicable", detail="Saved predictions only.")
    modules = Modules(
        C01=Module(status="available", detail=spec.digest()),
        C02=Module(status="available", detail=saved.original),
        C03=Module(status="available", detail=measures.panel_digest),
        C04=skip,
        C05=skip,
        C06=Module(status="available", detail="metrics"),
        C07=Module(
            status="blocked" if decision.verdict == "blocked" else "available", detail="decision"
        ),
        C08=Module(status="available", detail=run),
        C09=skip,
        C10=skip,
        C11=skip,
        C12=skip,
    )
    return AnalysisRecord(
        schema_version="analysis.v1",
        analysis_id="a-" + canonical_digest([run, measures.digest(), decision.digest(), runtime]),
        run_id=run,
        task="classification",
        mode="compare",
        run_status="committed",
        decision=decision,
        data=Dispositions(
            design=f"Saved rankings {saved.run} and {saved.against}. "
            "Identical cutoff and outcome vintage. Validation only.",
            source=spec.data.expected_rows,
            train=measures.train,
            validation=measures.validation,
            audit=measures.audit,
            purged=measures.purged,
            excluded=0,
            rejected=0,
            score=0,
            delivered=measures.validation,
        ),
        metrics=measures.metrics,
        diagnostics=(
            "No retraining or audit disclosure. Treat post-selection comparisons as exploratory.",
        ),
        modules=modules,
        reproduction=Reproduction(
            config=spec.digest(),
            input=sha256(source).hexdigest(),
            model=saved.candidate,
            runtime=runtime,
            inventory=("config.json", "predictions.json", "analysis.json", "inventory.json"),
            usage=spec.purpose.intended_use
            + ". Excluded uses include "
            + ", ".join(spec.purpose.excluded_uses),
        ),
    )
