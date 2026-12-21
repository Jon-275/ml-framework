"""Held-out geometric diagnostics over the same site roster and distance space."""

from itertools import combinations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.metrics.cluster import contingency_matrix

from .promotion_evidence import FloatArray

type Labels = NDArray[np.int64]


def _alignment(left: Labels, right: Labels) -> tuple[float, int, float]:
    """Use sorted labels for deterministic assignment. Unmatched sites count against fit."""
    if left.ndim != 1 or left.shape != right.shape or not len(left):
        raise ValueError("expected common validation anchors")
    counts = contingency_matrix(left, right)
    rows, cols = linear_sum_assignment(counts, maximize=True)
    matched = float(counts[rows, cols].sum()) / len(left)
    unmatched = abs(counts.shape[0] - counts.shape[1])
    sizes = counts.sum(axis=1)[rows] - counts.sum(axis=0)[cols]
    return matched, unmatched, float(np.abs(sizes).max() / len(left))


def agreement(left: Labels, right: Labels) -> float:
    """Return maximum one-to-one membership overlap, regardless of label names."""
    return _alignment(left, right)[0]


def _supported(labels: Labels, groups: int, minimum: int) -> bool:
    """Require all intended groups to be represented and sufficiently large."""
    _, counts = np.unique(labels, return_counts=True)
    return groups >= 2 and len(counts) == groups and bool(counts.min() >= max(2, minimum))


def separation(matrix: FloatArray, labels: Labels, groups: int, minimum: int) -> float | None:
    """Calculate Euclidean silhouette only where every anchor group is supported."""
    if not _supported(labels, groups, minimum):
        return None
    value = float(silhouette_score(matrix, labels))
    return value if np.isfinite(value) else None


def compare_seeds(
    assignments: dict[int, Labels], groups: int, minimum: int
) -> tuple[float | None, float | None, tuple[str, ...]]:
    """Describe all requested pairs and retain the weakest agreement for review."""
    if len(assignments) < 2 or not all(
        _supported(labels, groups, minimum) for labels in assignments.values()
    ):
        return None, None, ("Seed comparison withheld for insufficient cluster support.",)
    observations, overlaps, rand = [], [], []
    for (a, left), (b, right) in combinations(assignments.items(), 2):
        fraction, unmatched, change = _alignment(left, right)
        ari = float(adjusted_rand_score(left, right))
        observations.append(
            f"Seeds {a} and {b}, aligned agreement {fraction:.6g}, adjusted Rand {ari:.6g}, "
            f"{unmatched} unmatched groups, maximum matched share change {change:.3%}."
        )
        overlaps.append(fraction)
        rand.append(ari)
    observations.append(
        f"Mean overlap {np.mean(overlaps):.6g}, range {min(overlaps):.6g} to {max(overlaps):.6g}. "
        "The same sites and seeds recur across pairs. Minima describe sensitivity to "
        "initialization on this split."
    )
    return min(overlaps), min(rand), tuple(observations)


def describe(
    matrix: FloatArray, labels: Labels, groups: int, minimum: int, features: tuple[str, ...]
) -> tuple[str, ...]:
    """Show only supported validation profiles on the training-standardized scale."""
    if not _supported(labels, groups, minimum):
        return ("Group profiles withheld for insufficient support.",)
    rows = []
    for group in np.unique(labels):
        selected = matrix[labels == group]
        means = ", ".join(
            f"{name} {value:.4g}"
            for name, value in zip(features, selected.mean(axis=0), strict=True)
        )
        rows.append(
            f"Group {group}, {len(selected)} sites ({len(selected) / len(labels):.2%}). "
            f"Standardized validation means for {means}."
        )
    return tuple(rows)


def sensitivity(left: Labels, right: Labels, groups: int, minimum: int, description: str) -> str:
    """Check a perturbation on the original anchor roster, independently of the gate."""
    if not all(_supported(labels, groups, minimum) for labels in (left, right)):
        return f"{description} withheld for insufficient group support."
    return f"{description} matches {agreement(left, right):.3%} after label alignment."
