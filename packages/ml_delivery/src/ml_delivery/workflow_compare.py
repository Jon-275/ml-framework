"""Match time-qualified supplied estimates and compute one equal-business comparison."""

from __future__ import annotations

from datetime import timedelta
from hashlib import sha256

from ml_contracts.analysis import (
    AnalysisRecord,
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
        and rule.primary == "mae"
        and rule.weight == "entity"
        and rule.alpha == 0.05
        and rule.uncertainty == "paired_order"
        and isinstance(rule.seed, int)
        and rule.independent_unit == data.entity
        and rule.slices == ("all",)
        and not rule.secondary
        and data.mature_at
        and not data.totals
        and spec.output.unit == "USD"
        and spec.mode == "compare"
    ):
        raise ValueError("expected a supplied business expense design")
    fields = {f.role: f for f in data.fields}
    if (
        set(fields) != {"key", "entity", "time", "target", "candidate", "reference"}
        or len(fields) != len(data.fields)
        or data.key != (fields["key"].column,)
        or any(
            fields[r].unit != "USD" or fields[r].dtype != "float"
            for r in ("target", "candidate", "reference")
        )
    ):
        raise ValueError("expected complete USD pairs")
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
        metric="mae",
        unit="usd",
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


def analysis(
    run: str, spec: WorkflowSpec, source: bytes, panel: bytes, runtime: str
) -> AnalysisRecord:
    """Use saved matched predictions. A gain with inadequate support stays blocked."""
    plan, rows = supplied(spec, source)
    if PAIRS.dump_json(rows) != panel:
        raise ValueError("saved panel differs from the inspected source")
    result = compare_panel(plan, PAIRS.validate_json(panel))
    rule = spec.evaluation
    if not isinstance(rule, Evaluation) or not isinstance(spec.model, Pair):
        raise ValueError("comparison rule required")
    metric = MetricRecord(
        id="mae",
        scope="Matched observations, equal weight per business",
        source=result.panel_digest,
        status="available",
        reason="Paired result",
        unit="USD",
        direction="minimize",
        candidate=result.candidate_loss,
        baseline=result.reference_loss,
        gain=result.gain,
        minimum_gain=plan.gain_required,
        support=Support(rows=result.rows, units=result.units, events=None, series=None, groups=1),
        uncertainty=Uncertainty(
            method="Paired entity bootstrap, lower order statistic",
            level=0.95,
            lower=result.lower_95,
            upper=None,
            seed=str(plan.seed),
            resample="business",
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
    )
    skip = Module(status="inapplicable", detail="Supplied estimates only.")
    modules = Modules(
        C01=Module(status="available", detail=spec.digest()),
        C02=Module(status="available", detail=plan.snapshot_digest),
        C03=Module(status="available", detail=plan.digest()),
        C04=skip,
        C05=skip,
        C06=Module(status="available", detail=result.panel_digest),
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
        analysis_id="a-" + canonical_digest([run, evidence.digest(), decision.digest(), runtime]),
        run_id=run,
        task="regression",
        mode="compare",
        run_status="committed",
        decision=decision,
        data=Dispositions(
            design=f"{spec.model.candidate} against {spec.model.reference} "
            f"through {plan.evaluation_time.isoformat()}. "
            "Matched USD estimates. Each business contributes one average loss.",
            source=result.rows,
            train=0,
            validation=result.rows,
            audit=0,
            purged=0,
            excluded=0,
            rejected=0,
            score=0,
            delivered=result.rows,
        ),
        metrics=(metric,),
        diagnostics=("A positive gain means lower absolute error. No model was fitted.",),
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
            usage=spec.purpose.intended_use,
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
            usage=spec.purpose.intended_use,
        ),
    )
