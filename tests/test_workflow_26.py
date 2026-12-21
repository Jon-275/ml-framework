"""Independent checks for paired evidence on the complete approved panel."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ml_contracts.workflow import Evaluation


def rule(**changes: object) -> Evaluation:
    """Use the declared renewal rule unless a test changes a specific field."""
    payload = json.loads((Path(__file__).parent / "fixtures/workflow/renewal.json").read_bytes())
    return Evaluation.model_validate_json(json.dumps(payload["evaluation"] | changes))


def expenses() -> Evaluation:
    """The six-business comparison uses whole histories and an order statistic."""
    return rule(
        primary="mae",
        direction="minimize",
        secondary=[],
        baseline="supplied",
        min_rows=6,
        min_units=10,
        min_events=0,
        minimum_improvement=1,
        policy="expenses",
        independent_unit="business",
        weight="entity",
        seed=7,
        uncertainty="paired_order",
    )


def panel(
    labels: list[float], scores: list[float], prior: float = 0.5, units: list[int] | None = None
) -> bytes:
    """Join both methods directly to unique validation keys."""
    rows = [
        dict(
            key=str(i),
            unit=str(i if units is None else units[i]),
            partition="validation",
            label=y,
            candidate=x,
            baseline=prior,
        )
        for i, (y, x) in enumerate(zip(labels, scores, strict=True))
    ]
    return json.dumps(
        dict(counts=dict(train=0, validation=len(rows), audit=0, purged=0), rows=rows)
    ).encode()


def test_c06(monkeypatch: pytest.MonkeyPatch) -> None:
    """Count wins and precision at positive ranks independently of bootstrap draws."""
    from ml_framework import promotion_evidence as evidence

    calls = []
    original = evidence.score

    def counted(metric: str, y: evidence.FloatArray, x: evidence.FloatArray) -> float:
        calls.append(metric)
        return original(metric, y, x)

    monkeypatch.setattr(evidence, "score", counted)
    data = panel([1, 0, 1, 0], [0.9, 0.7, 0.6, 0.4])
    result = evidence.evaluate(data, rule(), model_digest="a" * 64, config_id="b" * 64)
    auc, ap = result.metrics
    assert auc.candidate == 3 / 4 and auc.baseline == 0.5 and auc.gain == 0.25
    assert ap.candidate == pytest.approx(5 / 6) and ap.baseline == 0.5
    assert calls == ["roc_auc", "roc_auc", "average_precision", "average_precision"]
    u = auc.uncertainty
    assert u.attempted == 1000 and u.seed
    draws = np.random.default_rng(int(u.seed)).integers(4, size=(1000, 4))
    assert u.omitted == sum(len(set(row % 2)) == 1 for row in draws) > 0
    assert u.lower is None
    assert result == evidence.evaluate(data, rule(), model_digest="a" * 64, config_id="b" * 64)
    missing = evidence.evaluate(
        panel([1, 1], [0.2, 0.7]), rule(), model_digest="a" * 64, config_id="b" * 64
    )
    for metric in missing.metrics:
        assert metric.status == "undefined" and metric.reason == "Only one class"
        assert metric.gain is metric.candidate is metric.baseline is None
        assert metric.support.events == 0 and metric.uncertainty.attempted == 0


def test_business_weighting() -> None:
    """An extra month for a high-error business changes neither weight nor support."""
    from ml_framework.promotion_evidence import evaluate

    data = panel([100] * 7, [107, 101, 101, 101, 101, 101, 107], 105, [0, 1, 2, 3, 4, 5, 0])
    metric = evaluate(data, expenses(), model_digest="a" * 64, config_id="b" * 64).metrics[0]
    assert metric.support.units == 6 and metric.support.rows == 7
    assert metric.candidate == 2 and metric.baseline == 5 and metric.gain == 3
    draws = np.random.default_rng(7).integers(6, size=(1000, 6))
    assert metric.uncertainty.lower == sorted(4 - list(draw).count(0) for draw in draws)[49]
    assert metric.uncertainty.usable == 1000


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("unit", ""),
        ("key", "1"),
        ("partition", "audit"),
        ("label", None),
        ("candidate", True),
        ("label", 2),
        ("candidate", 1.2),
        ("candidate", float("nan")),
        ("baseline", None),
        ("baseline", 0.8),
        ("invalid", 1),
    ],
)
def test_mismatch(field: str, value: Any) -> None:
    """Reject an incomplete pair, duplicate key or invalid input before measuring."""
    from ml_framework.promotion_evidence import evaluate

    data = json.loads(panel([1, 0], [0.9, 0.1]))
    data["rows"][0][field] = value
    with pytest.raises(ValueError):
        evaluate(json.dumps(data).encode(), rule(), model_digest="a" * 64, config_id="b" * 64)


def test_no_loss() -> None:
    """No implicit intersection or silent acceptance of missing rows."""
    from ml_framework.promotion_evidence import evaluate

    data = json.loads(panel([1, 0], [0.9, 0.1]))
    data["rows"].pop()
    with pytest.raises(ValueError):
        evaluate(json.dumps(data).encode(), rule(), model_digest="a" * 64, config_id="b" * 64)


def test_joint_histories() -> None:
    """Bootstrap mixed units jointly, including draws of a repeated account."""
    from ml_framework.promotion_evidence import evaluate

    params = rule(bootstrap_resamples=200)
    values = [0.9, 0.7, 0.6, 0.4, 0.1]
    labels: list[float] = [1, 0, 1, 0, 0]
    accounts = [0, 0, 1, 1, 1]
    result = evaluate(
        panel(labels, values, units=accounts), params, model_digest="a" * 64, config_id="b" * 64
    )
    metric = result.metrics[0]
    assert metric.support.units == metric.support.events == 2
    u = metric.uncertainty
    assert u.seed and u.usable == 200 and u.omitted == 0
    gains = []
    for draw in np.random.default_rng(int(u.seed)).integers(2, size=(200, 2)):
        pairs = [
            (x, y)
            for account in draw
            for x, y, g in zip(values, labels, accounts, strict=True)
            if account == g
        ]
        pos = [x for x, y in pairs if y]
        neg = [x for x, y in pairs if not y]
        gains.append(sum(p > n for p in pos for n in neg) / (len(pos) * len(neg)) - 0.5)
    assert metric.gain is not None
    assert u.lower == pytest.approx(min(metric.gain, float(np.quantile(gains, 0.05))))
    values[0] = 0.2
    edited = evaluate(
        panel(labels, values, units=accounts), params, model_digest="a" * 64, config_id="b" * 64
    )
    assert result.panel_digest != edited.panel_digest
