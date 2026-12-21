"""Check private terms by hand and keep the public permutation report aggregate."""

import json

import numpy as np
from tests.test_workflow_40 import observations, profile


def test_c11() -> None:
    """Reconcile the training-reference example and refuse a missing private scope."""
    from ml_framework.diagnostics import Explanation, Withheld, explain_verified

    def example(
        *, authorized: bool = False, method: str = "ridge", score: float = 5
    ) -> Explanation | Withheld:
        return explain_verified(
            algorithm=method,
            features=("x", "y"),
            intercept=1.0,
            weights=(2.0, -1.0),
            reference=(1.0, 1.0),
            observed=(3.0, 2.0),
            prediction=score,
            private_scope=authorized,
            tolerance=1e-10,
        )

    assert example() == Withheld("private_scope_required")
    assert example(authorized=True, method="kmeans") == Withheld("unsupported_model")
    assert example(authorized=True, score=4.9) == Withheld("prediction_mismatch")
    result = example(authorized=True)
    assert isinstance(result, Explanation)
    assert result.intercept == 2 and result.total("x") == 4 and result.total("y") == -1
    assert abs(result.prediction - 5) <= 1e-10


def test_holdout() -> None:
    """Keep all validation terms private under repeated site-aware permutation."""
    from ml_delivery.workflow_tabular import execute

    spec = profile("explain")
    bundle, panel, report = execute(
        spec, observations(), run_id="example", config_id=spec.digest(), runtime_digest="a" * 64
    )
    plain = profile("regression")
    before, original, prior = execute(
        plain, observations(), run_id="plain", config_id=plain.digest(), runtime_digest="a" * 64
    )
    assert (before, original, prior.metrics) == (bundle, panel, report.metrics)
    assert bundle and "reference" in json.loads(bundle)
    assert len(json.loads(panel)["rows"]) == 1500
    assert report.modules.C11.status == "available"
    notes = " ".join(report.diagnostics)
    for term in (
        "MAE increase",
        "10",
        "seed 7",
        "site histories",
        "training",
        "SD",
        "rank",
        "causal",
    ):
        assert term in notes
    assert "s001" not in report.model_dump_json()
    assert "terms" not in json.loads(panel)["rows"][0]


def test_permutations() -> None:
    """Correlated predictors can mask each other. Mixed signs withhold a ranking."""
    from ml_framework.workflow_permutation import permutation_notes

    def check(target: list[float]) -> str:
        values = np.arange(8, dtype=float)
        x = np.column_stack([values, values])
        return " ".join(
            permutation_notes(
                matrix=x,
                outcomes=np.array(target),
                predictions=values,
                weights=np.array([0.5, 0.5]),
                sites=("a", "b", "c", "d") * 2,
                times=("t1",) * 4 + ("t2",) * 4,
                names=("x", "y"),
                seed=7,
                repeats=10,
            )
        )

    assert "correlated" in check(list(range(8)))
    notes = check([0, 2, 1, 3, 4, 6, 5, 7])
    assert "unstable" in notes and "rank " not in notes
