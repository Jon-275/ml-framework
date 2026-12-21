"""Cluster evidence must survive label permutations and reject unsupported geometry."""

import json

import numpy as np
import pytest
from tests.test_workflow_40 import profile


def sites() -> bytes:
    """Create three well separated populations with one observation per site."""
    rows = ["Site,Date,Load,Known"]
    date = "1990-01-01T00:00:00Z"
    for i in range(1500):
        rows.append(f"p{i:04},{date},{100 * (i % 3) + i % 7},{date}")
    return ("\n".join(rows) + "\n").encode()


def test_cluster() -> None:
    """Read back integer assignments for each method and every seed comparison."""
    from ml_delivery.workflow_tabular import execute, inspect_design, verify_panel
    from ml_framework.workflow_clusters import agreement
    from sklearn.metrics import silhouette_score

    spec = profile("clustering")
    source = sites()
    counts = inspect_design(spec, source)
    assert counts == dict(train=900, validation=300, audit=300, purged=0)
    model, panel, report = execute(
        spec, source, run_id="sites", config_id=spec.digest(), runtime_digest="c" * 64
    )
    assert model
    verify_panel(spec, source, panel, counts)
    rows = json.loads(panel)["rows"]
    assert all(row["label"] is None and type(row["candidate"]) is int for row in rows)
    selected = [row for row in rows if row["partition"] == "validation"]
    values = np.array(
        [float(source.splitlines()[int(r["unit"][1:]) + 1].split(b",")[2]) for r in selected]
    ).reshape(-1, 1)
    primary, stability, ari = report.metrics
    assert primary.candidate == pytest.approx(
        silhouette_score(values, [r["candidate"] for r in selected])
    )
    assert primary.baseline == pytest.approx(
        silhouette_score(values, [r["baseline"] for r in selected])
    )
    assert stability.candidate == ari.candidate == 1
    assert sum("aligned agreement" in note for note in report.diagnostics) == 3
    assert agreement(np.array([1, 1, 0, 0]), np.array([0, 0, 1, 1])) == 1
    assert agreement(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0])) == 0.5


def test_unsupported() -> None:
    """A tiny group or a single assignment never produces a separation score."""
    from ml_framework.workflow_clusters import separation

    matrix = np.arange(6, dtype=float).reshape(-1, 1)
    for values in ([0] * 6, [0, 0, 0, 0, 0, 1], list(range(6))):
        assert separation(matrix, np.array(values), 2, 2) is None


def test_unstable() -> None:
    """One failed seed pair blocks a favorable structural score."""
    from ml_delivery.workflow_tabular import cluster_decision

    spec = profile("clustering")
    result = cluster_decision(spec, 300, 0.5, 0.7)
    assert result.verdict == "blocked" and "stability" in str(result.blockers).lower()
    assert cluster_decision(spec, 300, 0.5, 0.8).verdict == "eligible_for_review"
    assert cluster_decision(spec, 300, 0.01, 0.9).verdict == "retain_baseline"
    assert cluster_decision(spec, 300, None, None).verdict == "blocked"


def test_sparse_groups() -> None:
    """Never publish a partial group profile or supported verdict on a sparse partition."""
    from ml_delivery.workflow_tabular import execute

    spec = profile("clustering")
    data = spec.model_dump()
    data["evaluation"]["min_group_units"] = 110
    strict = type(spec).model_validate(data)
    _, _, record = execute(
        strict, sites(), run_id="sparse", config_id=strict.digest(), runtime_digest="a" * 64
    )
    assert record.decision.verdict == "blocked"
    assert all(m.status == "undefined" and m.candidate is None for m in record.metrics)
    assert all("Standardized validation means" not in d for d in record.diagnostics)
