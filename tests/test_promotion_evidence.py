"""The D3 promotion test in ml_delivery: proper metrics and a paired-bootstrap gain (P2-2).

Architecture review P2-2: the scheduler activated on one evaluation row and
any point gain (``p_promotion.py``: AP 0.5001 vs 0.5 on 1 row was eligible).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from ml_contracts import EvaluationRecord, ModelContract, PromotionPolicy, assess_candidate
from ml_delivery.demo import demo_policy
from ml_delivery.forecast_demo import forecast_policy
from ml_delivery.models import PUBLIC_PROMOTION_TESTS, public_policy
from ml_delivery.promotion_evidence import forecast_gain, score, tabular_gain

ROOT = Path(__file__).resolve().parents[1]
T0 = datetime(2026, 1, 1, tzinfo=UTC)


def _record(policy: PromotionPolicy, sha: str, value: float, rows: int) -> EvaluationRecord:
    """An evaluation of artifact ``sha`` scoring ``value`` on a ``rows``-row panel."""
    return EvaluationRecord(
        schema_version=policy.schema_version,
        model_id=policy.model_id,
        run_id="r-1",
        task="classification",
        artifact_sha256=sha * 64,
        policy_digest=policy.digest(),
        panel_digest="c" * 64,
        metric=policy.metric,
        score=value,
        expected_rows=rows,
        predicted_rows=rows,
        data_checks="passed",
        artifact_checks="passed",
        trained_through=T0,
        evaluation_start=T0 + timedelta(days=1),
        evaluation_end=T0 + timedelta(days=2),
        evaluated_at=T0 + timedelta(days=3),
    )


def _decide(policy: PromotionPolicy, y: np.ndarray, cand: np.ndarray, ref: np.ndarray) -> str:
    """The reason of the decision on outcomes ``y`` with scores ``cand`` vs ``ref``."""
    estimate = tabular_gain(policy, y, cand, ref, {"case": len(y)})
    decision = assess_candidate(
        policy,
        _record(policy, "a", score(policy.metric, y, cand), len(y)),
        _record(policy, "b", score(policy.metric, y, ref), len(y)),
        decided_at=T0 + timedelta(days=4),
        gain=estimate,
    )
    return decision.reason


def test_the_probe_case_of_one_row_and_a_tiny_gain_no_longer_activates() -> None:
    """P2-2 reproduction: a tiny panel and a noise-level gain retain the incumbent."""
    policy = demo_policy()
    rng = np.random.default_rng(1)
    y = np.array([0, 1] * 3, dtype=np.float64)
    reference = rng.uniform(size=6)
    candidate = reference + rng.normal(0, 0.01, 6)
    assert _decide(policy, y, candidate, reference) == "insufficient_events"


def test_a_noise_level_gain_on_a_large_panel_is_not_significant() -> None:
    """P2-2: enough events, but the bootstrap bound of a noise gain does not clear zero."""
    policy = demo_policy()
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 2_000).astype(np.float64)
    reference = y * 0.3 + rng.uniform(size=2_000)
    candidate = reference + rng.normal(0, 0.05, 2_000)
    assert _decide(policy, y, candidate, reference) in {
        "gain_not_significant",
        "no_improvement",
        "improvement_below_threshold",
    }


def test_a_clearly_better_candidate_activates() -> None:
    """P2-2: a large, consistent gain on enough events is eligible."""
    policy = demo_policy()
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 1_000).astype(np.float64)
    reference = rng.uniform(size=1_000)
    candidate = y * 0.6 + rng.uniform(size=1_000) * 0.4
    assert _decide(policy, y, candidate, reference) == "better_candidate"


def test_the_gain_is_reproducible_and_oriented_so_positive_is_better() -> None:
    """The seed comes from the evidence; an error metric's gain is reference minus candidate."""
    policy = public_policy(_bike_model())
    rng = np.random.default_rng(4)
    y = rng.normal(100, 10, 2_000)
    first = tabular_gain(policy, y, y + 1.0, y + 3.0, {"run": "x"})
    assert first == tabular_gain(policy, y, y + 1.0, y + 3.0, {"run": "x"})
    assert first is not None
    assert first.gain == pytest.approx(2.0) and 0 < first.lower_bound <= first.gain
    assert (first.events, first.units, first.resamples) == (2_000, 2_000, 1_000)


def test_classification_events_are_the_rarer_class() -> None:
    """D3: a classifier's events are its positives when they are rarer."""
    policy = demo_policy()
    y = np.array([1] * 40 + [0] * 960, dtype=np.float64)
    estimate = tabular_gain(policy, y, y * 0.9, np.full(1_000, 0.5), {"case": "rare"})
    assert estimate is not None
    assert estimate.events == 40


def test_the_forecast_gain_is_bootstrapped_over_series() -> None:
    """D3: MASE is a mean over series, so series are the resampling units."""
    policy = forecast_policy()
    candidate = np.array([0.9, 1.0, 1.1, 0.95] * 5)
    reference = candidate + 0.2
    estimate = forecast_gain(policy, candidate, reference, 1_440, {"case": "forecast"})
    assert estimate is not None
    assert (estimate.units, estimate.events) == (20, 1_440)
    assert estimate.gain == pytest.approx(0.2) and estimate.lower_bound == pytest.approx(0.2)


@pytest.mark.parametrize(
    "metric,expected",
    [("brier", 0.0625), ("mae", 0.25), ("roc_auc", 1.0)],
)
def test_scores(metric: str, expected: float) -> None:
    """The proper metrics score as defined."""
    y = np.array([0.0, 1.0, 0.0, 1.0])
    values = np.array([0.25, 0.75, 0.25, 0.75])
    assert score(metric, y, values) == pytest.approx(expected)
    assert score("log_loss", y, values) == pytest.approx(-np.log(0.75))


def _bike_model() -> ModelContract:
    """The committed bike ridge contract."""
    return ModelContract.model_validate_json((ROOT / "models/bike/ridge.json").read_text())


def test_the_committed_policies_carry_the_promotion_test() -> None:
    """P2-2: every committed policy is 0.2.0 and sized per model, not minimum_rows=1."""
    expected = {
        "bank": (500, 0.005, "roc_auc"),
        "bike": (1_000, 1.0, "mae"),
        "electricity": (1_000, 0.01, "mase"),
        "synthetic-renewal": (100, 0.02, "roc_auc"),
    }
    for name, (events, gain, metric) in expected.items():
        policy = PromotionPolicy.model_validate_json(
            (ROOT / "models" / name / "policy.json").read_text()
        )
        assert policy.schema_version == "0.2.0", name
        assert (policy.min_events, policy.minimum_improvement, policy.metric) == (
            events,
            gain,
            metric,
        ), name
        assert (policy.alpha, policy.bootstrap_resamples) == (0.05, 1_000)
    for name, model_file in [("bank", "logistic-regression.json"), ("bike", "ridge.json")]:
        model = ModelContract.model_validate_json((ROOT / "models" / name / model_file).read_text())
        assert json.loads(public_policy(model).model_dump_json()) == json.loads(
            (ROOT / "models" / name / "policy.json").read_text()
        )
        assert model.model_id in PUBLIC_PROMOTION_TESTS


def test_a_single_class_panel_gives_no_evidence_and_a_clear_decision() -> None:
    """Gemini: with one class only no AUC exists; no -inf bound, no crash, blocked."""
    policy = demo_policy(min_events=1)
    y = np.ones(200, dtype=np.float64)
    rng = np.random.default_rng(5)
    candidate, reference = rng.uniform(size=200), rng.uniform(size=200)
    assert tabular_gain(policy, y, candidate, reference, {"case": "one class"}) is None
    decision = assess_candidate(
        policy,
        _record(policy, "a", 0.5, 200),
        _record(policy, "b", 0.5, 200),
        decided_at=T0 + timedelta(days=4),
        gain=None,
    )
    assert (decision.status, decision.reason) == ("blocked", "missing_gain_evidence")


def test_a_panel_whose_every_resample_has_one_class_gives_no_evidence() -> None:
    """Gemini: one positive in 200 rows; resamples that miss it are dropped, never -inf."""
    from ml_delivery import promotion_evidence

    policy = demo_policy(min_events=1)
    y = np.zeros(3, dtype=np.float64)
    y[0] = 1.0
    values = np.array([0.9, 0.1, 0.2])

    def one_class(index: np.ndarray) -> np.ndarray:
        """Every resample is undefined."""
        return np.full(len(index), np.nan)

    assert np.isnan(promotion_evidence._lower_bound(3, one_class, 200, 0.05, 1))
    assert promotion_evidence._estimate("roc_auc", 1, 3, 0.4, float("nan"), 0.05, 200) is None
    estimate = tabular_gain(policy, y, values, values[::-1].copy(), {"case": "tiny"})
    assert estimate is None or np.isfinite(estimate.lower_bound)


def test_describe_ranking_from_recorded_draws() -> None:
    from ml_framework.evidence import describe_promotion

    policy = demo_policy().model_copy(update={"alpha": 0.025})
    draws: list[int] = []
    y = np.array([0.0, 1.0])
    gain = tabular_gain(policy, y, y, 1 - y, {}, entities=["a", "b"], record_usable=draws.append)
    assert gain and 0 < draws[0] < gain.resamples
    a, b = _record(policy, "a", 1.0, 2), _record(policy, "b", 0.0, 2)
    decision = assess_candidate(policy, a, b, decided_at=T0 + timedelta(days=4), gain=gain)
    forged = gain.model_copy(update={"gain": 2.0})
    altered = assess_candidate(policy, a, b, decided_at=decision.decided_at, gain=forged)
    with pytest.raises(ValueError):
        describe_promotion(policy, a, b, altered)
    old = describe_promotion(policy, a, b, decision)
    assert old.excluded_draws is None and old.sampling == "unknown" and old.lead_us is None
    detail = describe_promotion(policy, a, b, decision, sampling="entity", usable=draws[0])
    assert detail.weight == "panel" and detail.sampling == "entity" and detail.alpha == 0.025
    assert detail.excluded_draws == gain.resamples - draws[0] and detail.events == 1
    assert detail.direction == "candidate minus reference" and detail.baseline == b.artifact_sha256
    assert detail != describe_promotion(policy, a, b, decision, sampling="row", usable=draws[0])
    with pytest.raises(ValueError):
        detail.require_match(detail)
    for support in ({"events": 2}, {"units": 1}):
        malformed = decision.model_copy(update={"gain": gain.model_copy(update=support)})
        with pytest.raises(ValueError):
            describe_promotion(policy, a, b, malformed)
    for amount in (-1, 0, gain.resamples + 1):
        with pytest.raises(ValueError):
            describe_promotion(policy, a, b, decision, usable=amount)
    with pytest.raises(ValueError):
        describe_promotion(policy, b, a, decision)
    with pytest.raises(ValueError):
        describe_promotion(policy, a, b, decision.model_copy(update={"reference_sha256": "a" * 64}))


def test_describe_forecast_series_and_exclusions() -> None:
    from ml_contracts.forecast_evidence import (
        ForecastEvaluationRecord,
        ForecastFold,
        SeriesForecastMetric,
    )
    from ml_framework.evidence import describe_promotion

    policy = forecast_policy()

    def record(sha: str, value: float) -> ForecastEvaluationRecord:
        return ForecastEvaluationRecord(
            model_id=policy.model_id,
            run_id="run",
            artifact_sha256=sha * 64,
            policy_digest=policy.digest(),
            panel_digest="c" * 64,
            score=value,
            expected_rows=8,
            predicted_rows=8,
            data_checks="passed",
            artifact_checks="passed",
            evaluated_at=T0 + timedelta(days=6),
            excluded_zero_scale_series=("private-meter",),
            folds=tuple(
                ForecastFold(
                    cutoff=T0 + timedelta(days=i),
                    evaluation_start=T0 + timedelta(days=i + 1),
                    evaluation_end=T0 + timedelta(days=i + 3),
                    panel_digest="d" * 64,
                    training_rows=10,
                    series=tuple(
                        SeriesForecastMetric(series_id=str(n), rows=n, scale=1.0, mase=value)
                        for n in (1, 3)
                    ),
                )
                for i in (0, 2)
            ),
        )

    a, b = record("a", 1.0), record("b", 2.0)
    gain = forecast_gain(policy, np.ones(2), np.full(2, 2.0), 8, {})
    decision = assess_candidate(policy, a, b, decided_at=T0 + timedelta(days=7), gain=gain)
    detail = describe_promotion(policy, a, b, decision)
    assert detail.weight == detail.sampling == "series" and detail.units == 2
    assert detail.events == detail.rows == 8 and detail.zero_scale_series == 1
    assert detail.lead_us is None and "private-meter" not in detail.model_dump_json()


def test_describe_rows_with_mixed_label_histories() -> None:
    from ml_framework.evidence import describe_promotion

    policy = demo_policy().model_copy(
        update={"metric": "brier", "calibrated": True, "direction": "minimize"}
    )
    y = np.array([0.0, 1.0, 0.0, 1.0])
    gain = tabular_gain(policy, y, y, 1 - y, {}, entities=["a", "a", "b", "b"])
    a, b = _record(policy, "a", 0.0, 4), _record(policy, "b", 1.0, 4)
    decision = assess_candidate(policy, a, b, decided_at=T0 + timedelta(days=4), gain=gain)
    detail = describe_promotion(policy, a, b, decision, sampling="entity", horizon_days=1)
    assert detail.rows == 4 and detail.units == detail.events == 2
    assert detail.weight == "row" and detail.sampling == "entity"
    assert detail.lead_us == (86400000000, 86400000000)
    with pytest.raises(ValueError):
        describe_promotion(policy, a, b, decision, sampling="row")


def test_promotion_legacy_mean_rounding() -> None:
    from ml_framework.evidence import describe_promotion

    policy = public_policy(_bike_model())
    y = np.zeros(300)
    x = np.full(300, 100_000.0)
    r = x.copy()
    r[::3] += 1.01
    a, b = (
        _record(policy, k, score("mae", y, v), 300).model_copy(update={"task": "regression"})
        for k, v in (("a", x), ("b", r))
    )
    gain = tabular_gain(policy, y, x, r, {})
    decision = assess_candidate(policy, a, b, decided_at=T0 + timedelta(days=4), gain=gain)
    assert describe_promotion(policy, a, b, decision, unit="usd").score_unit == "usd"


def test_sparse_forecast_legacy_decisions() -> None:
    """Enumerate the eight equiprobable panels before any optional support check."""
    from examples.sparse_series import POLICY, panels
    from ml_framework.evidence import describe_promotion

    assert (POLICY.min_events, POLICY.minimum_improvement) == (100, 0.05)
    observed = {}
    for gains, candidate, reference, decision in panels():
        assert len(gains) == 3 and set(gains) <= {-0.5, 0.5}
        assert len(candidate.folds) == len(reference.folds) == 3
        for record, expected in ((candidate, [1 - g for g in gains]), (reference, [1.0] * 3)):
            assert record.expected_rows == record.predicted_rows == 216
            for i, fold in enumerate(record.folds):
                assert fold.evaluation_start == fold.cutoff + timedelta(hours=1)
                assert fold.evaluation_end == fold.cutoff + timedelta(hours=24)
                if i:
                    assert fold.cutoff == record.folds[i - 1].evaluation_end
                assert [item.mase for item in fold.series] == expected
                assert [item.rows for item in fold.series] == [24] * 3
        detail = describe_promotion(POLICY, candidate, reference, decision)
        assert (detail.events, detail.units, detail.sampling) == (216, 3, "series")
        gain = decision.gain
        assert gain and (gain.alpha, gain.resamples) == (0.05, 1000)
        assert gain.gain == sum(gains) / 3
        label = "".join("+" if x > 0 else "-" for x in gains)
        assert label not in observed
        observed[label] = (gain.lower_bound, decision.status, decision.reason)
    loss = (-0.5, "retain", "no_improvement")
    uncertain = (-1 / 6, "retain", "gain_not_significant")
    assert observed == {
        "---": loss,
        "--+": loss,
        "-+-": loss,
        "-++": uncertain,
        "+--": loss,
        "+-+": uncertain,
        "++-": uncertain,
        "+++": (0.5, "eligible", "better_candidate"),
    }
