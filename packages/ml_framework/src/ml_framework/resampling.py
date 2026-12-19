"""Experimental paired bootstrap for explicitly independent clusters."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Literal

import numpy as np

_DRAWS = 1999
type _Observer = Callable[[np.ndarray, np.ndarray], None]


@dataclass(frozen=True)
class Member:
    """One observation ID and its assigned cluster."""

    key: str
    cluster: str


@dataclass(frozen=True)
class PairedLoss:
    """The baseline and candidate losses for the same observation."""

    member: Member
    reference: float
    candidate: float


@dataclass(frozen=True)
class ClusterPlan:
    """Freeze roster order, sampling assumption, reporting labels and PCG64 seed words."""

    roster: tuple[Member, ...]
    cluster_key: str | None
    dependence: Literal["independent", "unknown", "common_shock"]
    unit: str
    seed: tuple[int, ...]


@dataclass(frozen=True)
class ClusterInterval:
    """Counts and inference for a single endpoint. A refusal omits both estimates."""

    expected: int
    observed: int
    matched: int
    clusters: int
    cluster_key: str | None
    unit: str
    seed: tuple[int, ...]
    independent_declared: bool
    blockers: tuple[str, ...]
    gain: float | None = None
    lower_95: float | None = None
    requested: int = _DRAWS
    attempted: int = 0
    usable: int = 0
    method: str = "equal-cluster paired bootstrap, PCG64, lower fifth percentile"

    @property
    def excluded(self) -> int:
        """Count nonfinite draws. A preflight refusal never attempts a draw."""
        return self.attempted - self.usable


def _label(value: object) -> bool:
    """Require a nonblank text label without coercing identities."""
    return type(value) is str and bool(value.strip())


def _valid(member: Member) -> bool:
    """Require both components of a pair assignment."""
    return isinstance(member, Member) and _label(member.key) and _label(member.cluster)


def _gain(row: PairedLoss) -> Fraction | None:
    """Reject nonfinite or lossy inputs before computing the paired reduction."""
    try:
        for value in (row.reference, row.candidate):
            if type(value) not in (float, int) or not math.isfinite(value) or float(value) != value:
                return None
        diff = float(row.reference) - float(row.candidate)
        return Fraction(row.reference) - Fraction(row.candidate) if math.isfinite(diff) else None
    except OverflowError:
        return None


def _panel(
    plan: ClusterPlan, rows: tuple[PairedLoss, ...]
) -> tuple[ClusterInterval, dict[str, list[Fraction]]]:
    """Account for every observation before any averaging or sampling."""
    blockers: set[str] = set()
    if not _label(plan.cluster_key):
        blockers.add("missing cluster key")
    if not _label(plan.unit):
        blockers.add("missing loss unit")
    if type(plan.roster) is not tuple:
        blockers.add("mutable roster")
    independent = type(plan.dependence) is str and plan.dependence == "independent"
    if not independent:
        blockers.add("unsupported dependence")
    if not (
        type(plan.seed) is tuple
        and plan.seed
        and all(type(i) is int and 0 <= i < 2**32 for i in plan.seed)
    ):
        blockers.add("invalid seed")
    roster: dict[str, str] = {}
    groups: dict[str, list[Fraction]] = {}
    for member in plan.roster:
        if not _valid(member):
            blockers.add("invalid roster identity")
            continue
        if member.key in roster:
            blockers.add("duplicate roster ID")
        roster[member.key] = member.cluster
        groups.setdefault(member.cluster, [])
    if len(groups) < 30:
        blockers.add("insufficient clusters")
    seen: set[str] = set()
    reductions: dict[str, Fraction] = {}
    for row in rows:
        gain = _gain(row)
        if gain is None:
            blockers.add("invalid loss")
        if not _valid(row.member):
            blockers.add("invalid pair identity")
            continue
        key = row.member.key
        if key in seen:
            blockers.add("duplicate pair")
        seen.add(key)
        if key not in roster:
            blockers.add("extra pair")
        elif roster[key] != row.member.cluster:
            blockers.add("changed cluster")
        elif gain is not None:
            reductions[key] = gain
    if roster.keys() - seen:
        blockers.add("missing pair")
    for key, cluster in roster.items():
        if key in reductions:
            groups[cluster].append(reductions[key])
    return ClusterInterval(
        expected=len(plan.roster),
        observed=len(rows),
        matched=len(reductions),
        clusters=len(groups),
        cluster_key=plan.cluster_key if _label(plan.cluster_key) else None,
        unit=plan.unit if _label(plan.unit) else "",
        seed=() if "invalid seed" in blockers else plan.seed,
        independent_declared=independent,
        blockers=tuple(sorted(blockers)),
    ), groups


def _draw_mean(values: list[float]) -> float:
    """Retain small terms across opposing cluster effects and flag overflow."""
    try:
        return math.fsum(values) / len(values)
    except OverflowError:
        return math.nan


def _bootstrap(
    means: np.ndarray,
    seed: tuple[int, ...],
    observe: _Observer | None,
    exact: list[Fraction] | None = None,
) -> np.ndarray:
    """Resample whole cluster means, limiting each batch to about 65,536 indices."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
    draws = np.empty(_DRAWS)
    batch = max(1, 65536 // len(means))
    # Cluster rounding can change the sign when large opposing effects cancel.
    margin = 4 * math.ulp(float(np.max(np.abs(means))))
    for start in range(0, _DRAWS, batch):
        chunk = draws[start : start + batch]
        indices = rng.integers(len(means), size=(len(chunk), len(means)))
        chunk[:] = [_draw_mean(row) for row in means[indices].tolist()]
        if exact is not None:
            for i in np.flatnonzero(np.abs(chunk) <= margin):
                chunk[i] = float(sum(exact[j] for j in indices[i]) / len(means))
        if observe is not None:
            indices.setflags(write=False)
            chunk.setflags(write=False)
            observe(indices, chunk)
    return draws


def _lower(draws: np.ndarray) -> float:
    """Use assessment's lower order statistic without interpolation or capping."""
    return float(np.quantile(draws, 0.05, method="lower"))


def _estimate(
    plan: ClusterPlan, rows: tuple[PairedLoss, ...], observe: _Observer | None = None
) -> ClusterInterval:
    """Allow the registered experiment to audit each draw on its exact sampled indices."""
    result, groups = _panel(plan, rows)
    if result.blockers:
        return result
    try:
        exact = [sum(values, Fraction()) / len(values) for values in groups.values()]
        gain = float(sum(exact) / len(exact))
        means = np.array(exact, dtype=float)
    except OverflowError:
        return replace(result, blockers=("nonfinite mean",))
    rounded = any(float(value) != value for value in exact)
    draws = _bootstrap(means, plan.seed, observe, exact if rounded else None)
    usable = int(np.isfinite(draws).sum())
    result = replace(result, attempted=len(draws), usable=usable)
    if result.excluded or result.attempted != result.requested:
        reasons = tuple(
            reason
            for fail, reason in (
                (result.excluded > 0, "nonfinite draw"),
                (result.attempted != result.requested, "draw count mismatch"),
            )
            if fail
        )
        return replace(result, blockers=reasons)
    return replace(result, gain=gain, lower_95=_lower(draws))


def cluster_interval(plan: ClusterPlan, rows: tuple[PairedLoss, ...]) -> ClusterInterval:
    """Estimate reference minus candidate loss with equal weight per cluster.

    Freeze the roster before scoring. Its first occurrences determine cluster order.
    Supply one loss pair per ID in any order. Declare independent clusters only
    after checking that shared shocks or overlapping outcomes do not cross them.
    The experimental floor is 30 clusters. Read blockers before using a bound.
    All 1,999 draws must be finite. No replacement draws are made on failure.
    """
    return _estimate(plan, rows)
