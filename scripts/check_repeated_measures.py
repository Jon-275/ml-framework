"""Reconcile two weighting rules on the frozen M27a synthetic study."""

import json
import math
import sys
from dataclasses import asdict, dataclass, replace
from datetime import timedelta
from fractions import Fraction
from typing import TextIO

import numpy as np
from ml_contracts import GainEstimate, PromotionPolicy, canonical_digest
from ml_framework import assessment, resampling
from ml_framework.evidence import frozen_panel
from ml_framework.promotion_evidence import tabular_gain

type Panel = tuple[assessment.Prediction, ...]

PLAN = "3c7a29c420877d4358b1a25258ed0be89079a537468ceb504b03f9722e288ee3"
PANEL = "67d23e531e1bea824f94a534df816fc53a56ae8989ab68edd1130057db67b3a5"


class Discrepancy(Exception):
    """A predeclared check failed."""


def require(condition: bool, check: str) -> None:
    """Keep checks active under optimized Python."""
    if not condition:
        raise Discrepancy(check)


def reconcile(name: str, value: float, expected: Fraction) -> None:
    """Compare against an exact fraction using the protocol's absolute tolerance."""
    require(math.isfinite(value) and abs(Fraction(value) - expected) <= Fraction(1, 10**12), name)


def gains(k: int) -> tuple[Fraction, Fraction]:
    """Return entity and row gains when k of eleven histories are long."""
    return Fraction(3 * k - 22, 11), Fraction(102 * k - 22, 99 * k + 11)


def bounds(
    entity: list[Fraction], row: list[Fraction], row_point: Fraction
) -> tuple[Fraction, Fraction]:
    """Apply both fifth percentile conventions to exactly 1,000 draws."""
    require(len(entity) == len(row) == 1000, "reference draws")
    ordered = sorted(row)
    return sorted(entity)[49], min(row_point, (ordered[49] + 19 * ordered[50]) / 20)


def reference() -> tuple[Fraction, Fraction]:
    """Compute both bounds from multiplicities without calling the engine's estimators."""
    # The long history is third in lexical order and last in order of appearance.
    # The second seed is the first 64 bits of the study digest in the protocol.
    entity = np.random.Generator(np.random.PCG64(7)).integers(11, size=(1000, 11))
    row = np.random.Generator(np.random.PCG64(16470377980061390079)).integers(11, size=(1000, 11))
    return bounds(
        [gains(draw.count(2))[0] for draw in entity.tolist()],
        [gains(draw.count(10))[1] for draw in row.tolist()],
        Fraction(80, 110),
    )


def fixture() -> tuple[assessment.Plan, Panel]:
    """Rebuild the original study with inputs pinned independently of submissions."""
    plan, _ = assessment.example()
    first = plan.population[0]
    members = tuple(
        first.model_copy(
            update=dict(
                key=f"k{i}",
                entity=f"u{min(i, 10)}",
                outcome_at=first.outcome_at + timedelta(seconds=i),
            )
        )
        for i in range(110)
    )
    frozen = plan.model_copy(
        update=dict(population=members, metric="mae", unit="usd", required_groups=("all", "absent"))
    )
    rows = tuple(
        assessment.Prediction(
            key=m.key, actual=0.0, candidate=2.0 if i < 10 else 0.0, reference=float(i >= 10)
        )
        for i, m in enumerate(members)
    )
    require(frozen.digest() == PLAN, "original plan")
    require(canonical_digest({r.key: r.digest() for r in rows}) == PANEL, "original predictions")
    return frozen, rows


@dataclass(frozen=True)
class Coverage:
    """Account for every submitted pair before estimation."""

    expected: int
    submitted: int
    matched: int
    blockers: tuple[str, ...]


def audit(plan: assessment.Plan, rows: Panel) -> Coverage:
    """Match each submitted observation and its assignment against the original plan."""
    frozen, original = fixture()
    reasons: set[str] = set()
    if plan != frozen:
        reasons.add("changed plan")
    assigned = {m.key: m for m in plan.population}
    expected = {m.key: (m, r) for m, r in zip(frozen.population, original, strict=True)}
    seen: set[str] = set()
    matched: set[str] = set()
    for row in rows:
        if row.key in seen:
            reasons.add("duplicate pair")
        seen.add(row.key)
        if row.key not in expected:
            reasons.add("extra pair")
        elif (assigned.get(row.key), row) != expected[row.key]:
            reasons.add("changed pair")
        else:
            matched.add(row.key)
    if expected.keys() - seen:
        reasons.add("missing pair")
    return Coverage(len(expected), len(rows), len(matched), tuple(sorted(reasons)))


def promotion(plan: assessment.Plan, rows: Panel) -> GainEstimate:
    """Check the legacy row estimate on a validated panel in frozen order."""
    policy = PromotionPolicy(
        schema_version="0.2.0",
        policy_id="observations",
        model_id="example",
        task="regression",
        metric="mae",
        direction="minimize",
    )
    usable: list[int] = []
    result = tabular_gain(
        policy,
        np.array([r.actual for r in rows]),
        np.array([r.candidate for r in rows]),
        np.array([r.reference for r in rows]),
        {"study": "unequal-history"},
        entities=[m.entity for m in plan.population],
        record_usable=usable.append,
    )
    if result is None or usable != [1000]:
        raise Discrepancy("usable promotion draws")
    require(
        (result.metric, result.units, result.events, result.resamples, result.alpha)
        == ("mae", 11, 11, 1000, 0.05),
        "promotion settings",
    )
    return result


def compare(
    plan: assessment.Plan,
    rows: Panel,
    *,
    primary_endpoints: tuple[tuple[str, str], ...] = (("mae", "entity"),),
) -> dict[str, object]:
    """Reconcile both gains and lower bounds only for the complete frozen study."""
    coverage = audit(plan, rows)
    require(coverage == Coverage(110, 110, 110, ()), "frozen pairs")
    try:
        ordered = frozen_panel(
            plan,
            rows,
            expected_plan=PLAN,
            expected_panel=PANEL,
            primary_endpoints=primary_endpoints,
        )
    except ValueError:
        raise Discrepancy("primary endpoint and frozen inputs") from None
    entity = assessment.compare(plan, ordered)
    row = promotion(plan, ordered)
    require(
        (
            entity.plan_digest,
            entity.panel_digest,
            entity.metric,
            entity.unit,
            entity.rows,
            entity.units,
            entity.groups,
            entity.blockers,
        )
        == (
            PLAN,
            PANEL,
            "mae",
            "usd",
            110,
            11,
            (("absent", 0), ("all", 11)),
            ("insufficient group absent", "gain not established"),
        ),
        "assessment evidence",
    )
    entity_bound, row_bound = reference()
    require(entity_bound == row_bound == -2, "finite and analytic fifth percentiles")
    reconcile("reference loss", entity.reference_loss, Fraction(1, 11))
    reconcile("candidate loss", entity.candidate_loss, Fraction(20, 11))
    reconcile("entity gain", entity.gain, Fraction(-19, 11))
    reconcile("row gain", row.gain, Fraction(80, 110))
    reconcile("entity bound", entity.lower_95, entity_bound)
    reconcile("row bound", row.lower_bound, row_bound)
    return {
        "measure": "Reference MAE minus candidate MAE in USD",
        "pairs": asdict(coverage),
        "entity": {
            **entity.model_dump(mode="json"),
            "configured_draws": plan.draws,
            "method": "Primary, equal entity weights, lower fifth percentile",
        },
        "row": {
            "gain": row.gain,
            "lower_95": row.lower_bound,
            "units": row.units,
            "usable": row.resamples,
            "excluded": 0,
            "method": "Descriptive, row weights, linear fifth percentile capped at gain",
        },
        "reference_draws_per_method": 1000,
        "exact_fifth_percentile": -2,
    }


def refusal(
    plan: resampling.ClusterPlan, rows: tuple[resampling.PairedLoss, ...], expected: Coverage
) -> dict[str, object]:
    """Require full diagnostics and no inference from the experimental method."""
    result = resampling.cluster_interval(plan, rows)
    require(
        Coverage(result.expected, result.observed, result.matched, result.blockers) == expected,
        "experimental refusal counts and reasons",
    )
    require(
        result.clusters == len({m.cluster for m in plan.roster})
        and result.attempted == result.usable == 0
        and result.gain is result.lower_95 is None,
        "experimental refusal estimates",
    )
    require(
        result.cluster_key == plan.cluster_key
        and result.unit == plan.unit
        and result.seed == plan.seed
        and result.requested == 1999
        and result.independent_declared is (plan.dependence == "independent")
        and result.method == "equal-cluster paired bootstrap, PCG64, lower fifth percentile",
        "experimental method",
    )
    return asdict(result)


def controls(plan: assessment.Plan, rows: Panel) -> dict[str, object]:
    """Prove that exclusions and unsupported dependence cannot yield a result."""
    roster = tuple(resampling.Member(m.key, m.entity) for m in plan.population)
    design = resampling.ClusterPlan(roster, "entity", "independent", "usd", (7,))
    losses = tuple(
        resampling.PairedLoss(m, r.reference, r.candidate)
        for m, r in zip(roster, rows, strict=True)
    )
    reassigned = replace(losses[0], member=replace(roster[0], cluster="u10"))
    short = plan.model_copy(update={"population": plan.population[1:]})
    edits = {
        "shortened": audit(short, rows[1:]),
        "dropped": audit(plan, rows[1:]),
        "repeated": audit(plan, rows[1:2] + rows[1:]),
    }
    require(
        edits
        == {
            "shortened": Coverage(110, 109, 109, ("changed plan", "missing pair")),
            "dropped": Coverage(110, 109, 109, ("missing pair",)),
            "repeated": Coverage(110, 110, 109, ("duplicate pair", "missing pair")),
        },
        "post hoc exclusions",
    )
    floor = "insufficient clusters"
    separate = tuple(resampling.Member(str(i), str(i)) for i in range(30))
    complete = tuple(resampling.PairedLoss(m, 1.0, 0.0) for m in separate)
    unsupported = Coverage(30, 30, 30, ("unsupported dependence",))
    return {
        "edits": {k: asdict(v) for k, v in edits.items()},
        "refusals": {
            "original": refusal(design, losses, Coverage(110, 110, 110, (floor,))),
            "removed": refusal(
                design, losses[1:], Coverage(110, 109, 109, (floor, "missing pair"))
            ),
            "duplicate": refusal(
                design,
                losses[1:2] + losses[1:],
                Coverage(110, 110, 109, ("duplicate pair", floor, "missing pair")),
            ),
            "reassigned": refusal(
                design,
                (reassigned, *losses[1:]),
                Coverage(110, 110, 109, ("changed cluster", floor)),
            ),
            "unknown": refusal(
                replace(design, roster=separate, dependence="unknown"), complete, unsupported
            ),
            "common_shock": refusal(
                replace(design, roster=separate, dependence="common_shock"), complete, unsupported
            ),
        },
    }


def main(out: TextIO, err: TextIO) -> int:
    """Emit one complete report on success. Keep unexpected error details private."""
    try:
        plan, rows = fixture()
        report = {
            **compare(plan, rows),
            **controls(plan, rows),
            "result": "Synthetic arithmetic reconciled. Population inference withheld.",
        }
        text = json.dumps(report, allow_nan=False, indent=2) + "\n"
        require(out.write(text) == len(text), "output")
        out.flush()
    except Discrepancy as exc:
        print(f"Report withheld. Check {exc}.", file=err)
        return 1
    except Exception:
        print("Report withheld. Check the environment and output destination.", file=err)
        return 1
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 1:
        sys.exit("Use check_repeated_measures.py without arguments.")
    sys.exit(main(sys.stdout, sys.stderr))
