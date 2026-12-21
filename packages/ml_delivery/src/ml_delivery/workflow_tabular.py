"""Inspect frozen rows and return tabular evidence to the sole execution coordinator."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import timedelta
from hashlib import sha256

import numpy as np
import pandas as pd
from ml_contracts import DatasetSpec, canonical_digest
from ml_contracts.analysis import (
    AnalysisRecord,
    Decision,
    Dispositions,
    Measure,
    Measures,
    MetricRecord,
    Module,
    Modules,
    Reproduction,
    Support,
    Uncertainty,
    Verdict,
    direction_for,
)
from ml_contracts.csv_format import parse_cell, parse_csv
from ml_contracts.data import ColumnSpec, SplitSpec
from ml_contracts.features import FeatureSpec
from ml_contracts.promotion import decide, workflow_seed
from ml_contracts.workflow import (
    Clusters,
    Evaluation,
    Explanation,
    FitModel,
    Partition,
    WorkflowSpec,
)
from ml_framework.algorithm_catalog import Descriptor
from ml_framework.data import Member, Membership, partition, row_key
from ml_framework.preprocessing import fit_fold
from ml_framework.promotion_evidence import FloatArray
from ml_framework.threads import single_threaded

from .intake import _instant
from .tabular_runner import cluster_plan, regression_plan


def _encode(value: object) -> bytes:
    """Use a stable nonexecutable representation for model state and paired scores."""
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


@dataclass(frozen=True)
class _Inputs:
    """Ordered, target-free numeric features, authorized labels and site identities."""

    plan: Descriptor
    rule: Evaluation
    dataset: DatasetSpec
    roster: Membership
    frame: pd.DataFrame
    sites: tuple[str, ...]
    labels: dict[str, float]

    def mask(self, stage: str) -> list[int]:
        """Return positions relative to retained observations."""
        return [i for i, m in enumerate(self.kept) if m.stage == stage]

    @property
    def kept(self) -> tuple[Member, ...]:
        """Drop only rows purged by the approved split."""
        return tuple(m for m in self.roster.members if m.stage != "purged")

    def outcomes(self, stage: str) -> FloatArray:
        """Open only the requested observed outcome panel."""
        return np.array([self.labels[m.key] for m in self.kept if m.stage == stage], dtype=float)


def _inputs(spec: WorkflowSpec, source: bytes) -> _Inputs:
    """Check exact types, keys, elapsed availability and every source disposition."""
    spec = WorkflowSpec.model_validate_json(spec.model_dump_json())
    model, rule, split, data = spec.model, spec.evaluation, spec.split, spec.data
    if not (
        isinstance(model, FitModel)
        and isinstance(rule, Evaluation)
        and isinstance(split, Partition)
        and not data.totals
        and spec.execution.schedule is None
        and (spec.explanation.method == "none" or model.task == "regression")
    ):
        raise ValueError("unsupported tabular workflow")
    clustering = model.task == "clustering"
    plan = cluster_plan(model) if clustering else regression_plan(model)
    if clustering:
        if not (
            data.key == (data.entity,)
            and split.strategy == "group"
            and spec.purpose.horizon_hours == 0
            and data.target is None
            and len(rule.seeds) == len(set(rule.seeds))
        ):
            raise ValueError("expected one observation per site and distinct seeds")
    elif not (
        data.key == (data.entity, data.time)
        and split.strategy == "temporal"
        and spec.purpose.horizon_hours > 0
        and data.target
    ):
        raise ValueError("expected dated site costs")
    features = [f for f in data.fields if f.role == "feature"]
    if any(f.dtype != "float" for f in features) or any(f.role == "key" for f in data.fields):
        raise ValueError("use numeric feature columns and site keys")
    dataset = DatasetSpec(
        dataset_id=data.dataset,
        primary_key=data.key,
        time_column=data.time,
        # Forward holdout predicts another date at observed sites. Split whole
        # site-days, then sample complete site histories in paired inference.
        entity_columns=data.key,
        columns=tuple(
            ColumnSpec(name=f.column, dtype=f.dtype, nullable=False, availability="at_origin")
            for f in data.fields
            if f.role != "target"
        ),
        features=tuple(f.column for f in features),
        split=SplitSpec(
            strategy="entity" if clustering else "temporal",
            validation_fraction=split.validation_fraction,
            test_fraction=split.audit_fraction,
            seed=split.seed,
        ),
    )
    fields = {f.column: f.source for f in data.fields}
    columns = set(fields.values()) | {f.available_at for f in features}
    if data.mature_at:
        columns.add(data.mature_at)
    table = parse_csv(source, columns=sorted(columns))
    if len(table.rows) != data.expected_rows:
        raise ValueError("wrong source row count")
    rows = []
    timings = {}
    numeric = FeatureSpec(name="value", dtype="float")
    raw_rows = dict(zip(table.row_numbers, table.records(), strict=True))
    for ordinal, raw in raw_rows.items():
        site = raw[fields[data.entity]]
        origin = _instant(raw[fields[data.time]])
        mature = _instant(raw[data.mature_at]) if data.mature_at else origin
        if (
            not site.strip()
            or mature > data.cutoff
            or mature < origin + timedelta(hours=spec.purpose.horizon_hours)
            or any(_instant(raw[f.available_at]) > origin for f in features)
        ):
            raise ValueError("invalid site or timing")
        row = {
            data.entity: site,
            data.time: origin,
            **{f.column: parse_cell(numeric, raw[f.source]) for f in features},
        }
        key = row_key(tuple(row[k] for k in data.key))
        timings[key] = (ordinal, mature)
        rows.append(row)
    frame = pd.DataFrame(rows)
    roster = partition(frame, dataset, timings, split.gap_hours)
    ordered = roster.select(frame, dataset, "train", "validation", "audit")
    labels = {}
    if data.target:
        for m in roster.members:
            if m.stage in ("train", "validation"):
                y = parse_cell(numeric, raw_rows[m.source_row][fields[data.target]])
                if not isinstance(y, float):
                    raise ValueError("missing numeric outcome")
                labels[m.key] = y
    return _Inputs(
        plan,
        rule,
        dataset,
        roster,
        ordered[list(dataset.features)],
        tuple(ordered[data.entity]),
        labels,
    )


def inspect_design(spec: WorkflowSpec, source: bytes) -> dict[str, int]:
    """Inspect a complete source without fitting or accessing storage."""
    return _inputs(spec, source).roster.counts


def _panel(data: _Inputs, candidate: FloatArray, baseline: FloatArray) -> bytes:
    """Emit one record per retained key. Only validation carries outcomes."""
    rows = []
    cast = int if data.plan.model.task == "clustering" else float
    for member, site, new, old in zip(data.kept, data.sites, candidate, baseline, strict=True):
        rows.append(
            dict(
                key=member.key,
                unit=site,
                partition=member.stage,
                label=data.labels.get(member.key) if member.stage == "validation" else None,
                candidate=cast(new),
                baseline=cast(old),
            )
        )
    return _encode(dict(counts=data.roster.counts, rows=rows))


def verify_panel(spec: WorkflowSpec, source: bytes, panel: bytes, counts: dict[str, int]) -> None:
    """Reconcile authenticated bytes against membership and label scope without refitting."""
    data = _inputs(spec, source)
    try:
        rows = json.loads(panel)["rows"]
        methods = []
        for name in ("candidate", "baseline"):
            values = [row[name] for row in rows]
            if any(type(x) not in (int, float) or not math.isfinite(x) for x in values):
                raise ValueError("invalid score")
            params = data.plan.model.parameters
            if isinstance(params, Clusters):
                count = params.n_clusters if name == "candidate" else 2
                if any(type(x) is not int or not 0 <= x < count for x in values):
                    raise ValueError("invalid cluster assignment")
            methods.append(np.array(values))
        if counts != data.roster.counts or panel != _panel(data, methods[0], methods[1]):
            raise ValueError("unmatched observations")
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("invalid prediction panel") from exc


def _descriptive() -> Uncertainty:
    """A descriptive comparison has no confidence claim."""
    return Uncertainty(
        method="Descriptive only",
        level=None,
        lower=None,
        upper=None,
        seed=None,
        resample="No resampling",
        attempted=0,
        usable=0,
        omitted=0,
    )


def _regression(
    data: _Inputs, panel: bytes, model_id: str, spec: WorkflowSpec
) -> tuple[tuple[MetricRecord, ...], Decision, tuple[str, ...]]:
    """Use paired site histories to measure validation loss in the original units."""
    rule = data.rule
    if rule.alpha is None:
        raise ValueError("missing inference rule")
    rows = [r for r in json.loads(panel)["rows"] if r["partition"] == "validation"]
    units, group = np.unique([r["unit"] for r in rows], return_inverse=True)
    residuals = np.array(
        [[r[name] - r["label"] for r in rows] for name in ("candidate", "baseline")]
    )
    absolute = np.abs(residuals)
    mae = absolute.mean(axis=1)
    gain = float(mae[1] - mae[0])
    panel_id = canonical_digest(rows)
    prior = canonical_digest({"median": rows[0]["baseline"]})
    seed = workflow_seed(panel_id, rule.digest())
    support = Support(rows=len(rows), units=len(units), events=None, series=None, groups=1)
    interval = _descriptive()
    if len(units) > 1:
        rng = np.random.Generator(np.random.PCG64(seed))
        sums = np.bincount(group, weights=absolute[1] - absolute[0])
        counts = np.bincount(group)
        draws = np.empty(rule.bootstrap_resamples)
        for i in range(len(draws)):
            index = rng.integers(0, len(units), len(units))
            draws[i] = sums[index].sum() / counts[index].sum()
        interval = Uncertainty(
            method="Paired percentile, linear, capped at gain",
            level=1 - rule.alpha,
            lower=min(gain, float(np.quantile(draws, rule.alpha))),
            upper=None,
            seed=str(seed),
            resample=f"Whole sites, PCG64, NumPy {np.__version__}, "
            f"sorted order {canonical_digest(units.tolist())}",
            attempted=len(draws),
            usable=len(draws),
            omitted=0,
        )
    metrics = []
    scores = {
        "mae": mae,
        "rmse": np.sqrt((residuals**2).mean(axis=1)),
        "bias": residuals.mean(axis=1),
    }
    for name in (rule.primary, *rule.secondary):
        new, old = map(float, scores[name])
        metrics.append(
            MetricRecord(
                id=name,
                scope="Validation, row weighted",
                source=panel_id,
                status="available",
                reason="Paired result",
                unit="USD",
                direction=direction_for(name),
                candidate=new,
                baseline=old,
                gain=None if name == "bias" else old - new,
                minimum_gain=rule.minimum_improvement if name == "mae" else None,
                support=support,
                uncertainty=interval if name == "mae" else _descriptive(),
            )
        )
    evidence = Measures(
        panel_digest=panel_id,
        rule_digest=rule.digest(),
        candidate_digest=model_id,
        reference_digest=prior,
        config_id=spec.digest(),
        metrics=tuple(metrics),
        **data.roster.counts,
    )
    decision = decide(
        evidence,
        rule,
        question=spec.purpose.question,
        owner=spec.purpose.reviewer,
        min_cell=spec.output.min_cell,
    )
    lo, hi = np.quantile(residuals[0], [0.05, 0.95])
    spread = float(np.ptp(np.quantile(data.outcomes("train"), [0.25, 0.75])))
    notes = (
        f"Signed error in USD (prediction minus actual), 5th percentile {lo:.6g}, "
        f"95th percentile {hi:.6g}. Positive errors overstate costs.",
        f"Validation MAE / training interquartile range {mae[0] / spread:.6g}."
        if spread
        else "Scaled error unavailable because training spread is zero.",
        "The uncertainty calculation assumes independent sites. Shared shocks can weaken it.",
    )
    return tuple(metrics), decision, notes


def cluster_decision(
    spec: WorkflowSpec, units: int, gain: float | None, stability: float | None
) -> Decision:
    """Apply structural point and initialization gates with no inferential claim."""
    rule = spec.evaluation
    if not isinstance(rule, Evaluation) or rule.stability_min is None:
        raise ValueError("missing stability rule")
    blockers = []
    if units < max(rule.min_rows, rule.min_units, spec.output.min_cell):
        blockers.append("Validation support falls below the required minimum.")
    if gain is None or not math.isfinite(gain):
        blockers.append("Insufficient support for paired separation.")
    if stability is None or not math.isfinite(stability) or stability < rule.stability_min:
        blockers.append("Stability is unavailable or below the minimum.")
    verdict: Verdict
    if blockers:
        verdict = "blocked"
        summary = "The grouping lacks sufficient evidence for review."
        action = "Review group sizes and initialization sensitivity."
    elif gain is not None and gain > 0 and gain >= rule.minimum_improvement:
        verdict = "eligible_for_review"
        summary = "The grouping meets the separation and stability criteria."
        action = "Review the grouping on independent sites and alternate scalings."
    else:
        verdict = "retain_baseline"
        summary = "Separation did not improve enough."
        action = "Keep the two-group comparison for further analysis."
    return Decision(
        question=spec.purpose.question,
        owner=spec.purpose.reviewer,
        verdict=verdict,
        blockers=tuple(blockers),
        summary=summary,
        action=action,
        criteria=f"Positive silhouette gain of at least {rule.minimum_improvement} and "
        f"minimum aligned agreement of at least {rule.stability_min}.",
        limitations="Internal geometry only. No business impact or statistical confidence claim.",
    )


def _clustering(
    data: _Inputs, spec: WorkflowSpec, matrix: FloatArray, state: dict[str, object]
) -> tuple[bytes, bytes, tuple[MetricRecord, ...], Decision, tuple[str, ...]]:
    """Train on disjoint sites and restore each codebook before measuring shared anchors."""
    from ml_framework.workflow_clusters import compare_seeds, describe, sensitivity, separation

    train, valid = data.mask("train"), data.mask("validation")
    rule = data.rule
    params = data.plan.model.parameters
    if not isinstance(params, Clusters) or len(train) < params.n_clusters:
        raise ValueError("insufficient training sites")
    k = params.n_clusters
    codebooks = {}
    for name, groups, seed in (
        ("candidate", k, params.random_state),
        ("baseline", 2, params.random_state),
        *((str(seed), k, seed) for seed in rule.seeds),
    ):
        model = data.plan.build().set_params(n_clusters=groups, random_state=seed)
        model.fit(matrix[train])
        codebooks[name] = model
    state["centers"] = {name: m.cluster_centers_.tolist() for name, m in codebooks.items()}
    bundle = _encode(state)
    saved = json.loads(bundle)
    x = (data.frame[saved["features"]].to_numpy() - saved["center"]) / saved["scale"]
    assigned = {}
    for name, model in codebooks.items():
        expected = model.predict(matrix)
        model.cluster_centers_ = np.asarray(saved["centers"][name])
        restored = model.predict(x).astype(np.int64)
        if not np.array_equal(expected, restored):
            raise ValueError("restored KMeans assignments differ")
        assigned[name] = restored
    panel = _panel(data, assigned["candidate"], assigned["baseline"])
    minimum = max(rule.min_group_units, spec.output.min_cell)
    new = separation(x[valid], assigned["candidate"][valid], k, minimum)
    old = separation(x[valid], assigned["baseline"][valid], 2, minimum)
    if new is None or old is None:
        new = old = gain = None
    else:
        gain = new - old
    stability, ari, notes = compare_seeds(
        {seed: assigned[str(seed)][valid] for seed in rule.seeds}, k, minimum
    )
    anchors = assigned["candidate"][valid]
    notes += describe(x[valid], anchors, k, minimum, data.dataset.features)
    raw = data.frame.to_numpy()
    unscaled = data.plan.build().fit(raw[train]).predict(raw[valid])
    notes += (sensitivity(anchors, unscaled, k, minimum, "Refit without scaling"),)
    for seed in rule.seeds:
        indices = np.random.Generator(np.random.PCG64(seed)).choice(train, len(train))
        labels = data.plan.build().fit(matrix[indices]).predict(matrix[valid])
        notes += (
            sensitivity(
                anchors,
                labels,
                k,
                minimum,
                f"Training site bootstrap with fixed scaling and PCG64 seed {seed}",
            ),
        )
    decision = cluster_decision(spec, len(valid), gain, stability)
    metrics = []
    name_id: Measure
    for name_id, value, floor in (
        ("silhouette", new, rule.minimum_improvement),
        ("stability", stability, rule.stability_min),
        ("adjusted_rand", ari, None),
    ):
        if name_id == "adjusted_rand" and name_id not in rule.secondary:
            continue
        paired = name_id == "silhouette"
        metrics.append(
            MetricRecord(
                id=name_id,
                scope="Validation sites" if paired else "Minimum across validation seed pairs",
                source=sha256(panel if paired else bundle).hexdigest(),
                status="available" if value is not None else "undefined",
                reason="Insufficient support"
                if value is None
                else ("Paired result" if paired else "Descriptive only"),
                unit="fraction" if name_id == "stability" else "unitless",
                direction="maximize",
                candidate=value,
                baseline=old if paired else None,
                gain=gain if paired else None,
                minimum_gain=floor,
                support=Support(
                    rows=len(valid),
                    units=len(valid),
                    events=None,
                    series=None,
                    groups=k if value is not None else None,
                ),
                uncertainty=_descriptive(),
            )
        )
    return bundle, panel, tuple(metrics), decision, notes


def _explain(
    data: _Inputs,
    request: Explanation,
    matrix: FloatArray,
    scores: FloatArray,
    bundle: bytes,
    minimum: int,
) -> tuple[str, ...]:
    """Verify private Ridge terms and return only the held-out aggregate."""
    from ml_framework.diagnostics import Withheld, explain_verified
    from ml_framework.workflow_permutation import permutation_notes

    saved = json.loads(bundle)
    valid = data.mask("validation")
    sites = tuple(data.sites[i] for i in valid)
    if len(set(sites)) < max(minimum, data.rule.min_units):
        return ("Explanation withheld for insufficient site support.",)
    features = tuple(saved["features"])
    for i in valid:
        result = explain_verified(
            algorithm=data.plan.algorithm,
            features=features,
            intercept=saved["intercept"],
            weights=tuple(saved["weights"]),
            reference=tuple(saved["reference"]),
            observed=tuple(matrix[i]),
            prediction=float(scores[i]),
            tolerance=request.tolerance,
            private_scope=True,
        )
        if isinstance(result, Withheld):
            raise ValueError("unable to verify private Ridge terms")
    members = data.kept
    return (
        f"Private Ridge contributions relative to the transformed training means reconcile "
        f"to validation scores within {request.tolerance:g} USD on the identity scale.",
        *permutation_notes(
            matrix=matrix[valid],
            outcomes=data.outcomes("validation"),
            predictions=scores[valid],
            weights=np.asarray(saved["weights"]),
            names=features,
            sites=sites,
            times=tuple(members[i].observed.isoformat() for i in valid),
            seed=request.seed,
            repeats=request.repeats,
        ),
    )


def execute(
    spec: WorkflowSpec, source: bytes, *, run_id: str, config_id: str, runtime_digest: str
) -> tuple[bytes | None, bytes, AnalysisRecord]:
    """Fit on frozen training rows, reconstruct numeric state and check prediction parity."""
    if spec.digest() != config_id:
        raise ValueError("configuration changed")
    data = _inputs(spec, source)
    train = data.mask("train")
    features = fit_fold(data.frame.iloc[train], data.dataset)
    matrix = np.asarray(features.transform(data.frame), dtype=float)
    scaler = features.pipeline.named_transformers_["numeric"]["scale"]
    state: dict[str, object] = dict(
        descriptor=data.plan.fingerprint,
        features=list(data.dataset.features),
        center=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
    )
    if data.plan.model.task == "clustering":
        with single_threaded():
            bundle, panel, metrics, decision, notes = _clustering(data, spec, matrix, state)
        design = (
            f"{spec.purpose.population}. Grouped holdout by site. KMeans with "
            f"{data.plan.model.parameters.model_dump_json()} versus two groups. "
            "Common Euclidean distances after training-only standardization."
        )
        model_id = sha256(bundle).hexdigest()
    else:
        model = data.plan.build()
        with single_threaded():
            y = data.outcomes("train")
            model.fit(matrix[train], y)
            state.update(
                weights=model.coef_.tolist(),
                intercept=float(model.intercept_),
                median=float(np.median(y)),
                reference=matrix[train].mean(axis=0).tolist(),
            )
            bundle = _encode(state)
            saved = json.loads(bundle)
            x = (data.frame[saved["features"]].to_numpy() - saved["center"]) / saved["scale"]
            predicted = x @ np.array(saved["weights"]) + saved["intercept"]
            if not np.array_equal(predicted, model.predict(matrix)):
                raise ValueError("restored Ridge scores differ")
            panel = _panel(data, predicted, np.full(len(x), saved["median"]))
        model_id = sha256(bundle).hexdigest()
        metrics, decision, notes = _regression(data, panel, model_id, spec)
        if isinstance(spec.explanation, Explanation):
            notes += _explain(data, spec.explanation, x, predicted, bundle, spec.output.min_cell)
        design = (
            f"{spec.purpose.population}. Forward validation by date. "
            f"Ridge versus training median with {data.plan.model.parameters.model_dump_json()}. "
            "Numeric inputs standardized on training data. Costs in USD."
        )
    counts = data.roster.counts
    source_id = sha256(source).hexdigest()
    identity = canonical_digest(
        [
            run_id,
            config_id,
            runtime_digest,
            model_id,
            source_id,
            sha256(panel).hexdigest(),
            decision.digest(),
        ]
    )
    skip = Module(status="inapplicable", detail="Not requested.")
    modules = Modules(
        C01=Module(status="available", detail=config_id),
        C02=Module(status="available", detail=source_id),
        C03=Module(status="available", detail=data.roster.digest),
        C04=Module(status="available", detail=features.digest),
        C05=Module(status="available", detail=model_id),
        C06=Module(status="available", detail="metrics"),
        C07=Module(
            status="blocked" if decision.verdict == "blocked" else "available",
            detail=data.rule.digest(),
        ),
        C08=Module(status="available", detail=run_id),
        C09=skip,
        C10=skip,
        C11=Module(status="available", detail="diagnostics")
        if isinstance(spec.explanation, Explanation)
        else skip,
        C12=skip,
    )
    return (
        bundle,
        panel,
        AnalysisRecord(
            schema_version="analysis.v1",
            analysis_id=identity,
            run_id=run_id,
            task=data.plan.model.task,
            mode="fit_and_evaluate",
            run_status="committed",
            decision=decision,
            metrics=metrics,
            diagnostics=notes,
            modules=modules,
            data=Dispositions(
                design=design,
                source=spec.data.expected_rows,
                rejected=0,
                excluded=0,
                score=0,
                delivered=len(data.kept),
                **counts,
            ),
            reproduction=Reproduction(
                config=config_id,
                input=source_id,
                model=model_id,
                runtime=runtime_digest,
                inventory=(
                    "config.json",
                    "source.csv",
                    "bundle.bin",
                    "predictions.json",
                    "analysis.json",
                    "inventory.json",
                ),
                usage=spec.purpose.intended_use
                + ". No activation. Excluded uses include "
                + ", ".join(spec.purpose.excluded_uses),
            ),
        ),
    )


def apply_numeric(model: FitModel, frame: pd.DataFrame, bundle: bytes) -> list[int | float]:
    """Apply a digest-verified private codebook or coefficient vector without fitting."""
    plan = cluster_plan(model) if model.task == "clustering" else regression_plan(model)
    try:
        saved = json.loads(bundle)
        size = len(frame.columns)
        center, scale = (np.asarray(saved[name], dtype=float) for name in ("center", "scale"))
        if (
            saved["descriptor"] != plan.fingerprint
            or saved["features"] != list(frame.columns)
            or center.shape != (size,)
            or scale.shape != (size,)
            or np.any(scale <= 0)
            or not np.isfinite(scale).all()
        ):
            raise ValueError("FEATURE_MISMATCH")
        with single_threaded():
            values = (frame.to_numpy(dtype=float) - center) / scale
            if not np.isfinite(values).all():
                raise ValueError("invalid transformed inputs")
            if isinstance(model.parameters, Clusters):
                from sklearn.metrics import pairwise_distances_argmin

                centers = np.asarray(saved["centers"]["candidate"], dtype=float)
                if centers.shape != (model.parameters.n_clusters, size):
                    raise ValueError("invalid codebook")
                return [int(v) for v in pairwise_distances_argmin(values, centers)]
            weights = np.asarray(saved["weights"], dtype=float)
            if weights.shape != (size,):
                raise ValueError("invalid slope")
            result = values @ weights + float(saved["intercept"])
            return [float(v) for v in result]
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("invalid saved numeric state") from exc
