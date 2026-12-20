from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from ml_contracts import EvaluationRecord, GainEstimate, PromotionPolicy, assess_candidate
from pydantic import JsonValue, ValidationError

AT = datetime(2026, 1, 3, tzinfo=UTC)


def policy(task: str = "forecasting", **changes: Any) -> PromotionPolicy:
    """A 0.2.0 (D3) policy; ``schema_version="0.1.0"`` and its fields give a legacy one."""
    data = {
        "schema_version": "0.2.0",
        "min_events": 10,
        "policy_id": "accuracy-v1",
        "model_id": "demo",
        "task": task,
        "metric": "mase",
        "direction": "minimize",
        **changes,
    }
    return PromotionPolicy.model_validate_json(json.dumps(data))


def evaluation(p: PromotionPolicy, score: float = 0.5, **changes: Any) -> EvaluationRecord:
    data = {
        "schema_version": p.schema_version,
        "model_id": "demo",
        "run_id": "run-1",
        "task": p.task,
        "artifact_sha256": "a" * 64,
        "policy_digest": p.digest(),
        "panel_digest": "b" * 64,
        "metric": p.metric,
        "score": score,
        "expected_rows": 24,
        "predicted_rows": 24,
        "data_checks": "passed",
        "artifact_checks": "passed",
        "trained_through": "2026-01-01T00:00:00Z",
        "evaluation_start": "2026-01-02T00:00:00Z",
        "evaluation_end": "2026-01-02T23:00:00Z",
        "evaluated_at": "2026-01-03T00:00:00Z",
        **changes,
    }
    return EvaluationRecord.model_validate_json(json.dumps(data))


def gain(
    p: PromotionPolicy, point: float = 0.3, lower: float = 0.2, events: int = 24, *, units: int = 24
) -> GainEstimate:
    """A paired-bootstrap gain estimate for ``p``'s metric."""
    return GainEstimate(
        metric=p.metric,
        events=events,
        units=units,
        gain=point,
        lower_bound=lower,
        alpha=0.05,
        resamples=1000,
    )


def test_better_forecast_is_eligible_but_not_activated() -> None:
    p = policy()
    candidate, reference = evaluation(p), evaluation(p, 0.8, artifact_sha256="c" * 64)
    decision = assess_candidate(p, candidate, reference, decided_at=AT, gain=gain(p))
    assert (decision.status, decision.reason) == ("eligible", "better_candidate")
    assert decision.candidate_evaluation_digest == candidate.digest()
    assert decision.reference_evaluation_digest == reference.digest()
    assert decision.schema_version == "0.2.0" and decision.gain == gain(p)


@pytest.mark.parametrize(
    "score,reason",
    [(0.8, "no_improvement"), (0.9, "no_improvement"), (0.79, "improvement_below_threshold")],
)
def test_ties_worse_and_small_improvements_retain(score: float, reason: str) -> None:
    p = policy(minimum_improvement=0.05)
    point = 0.8 - score
    estimate = gain(p, point, point / 2 if point > 0 else point - 0.1)
    decision = assess_candidate(
        p,
        evaluation(p, score),
        evaluation(p, 0.8, artifact_sha256="c" * 64),
        decided_at=AT,
        gain=estimate,
    )
    assert (decision.status, decision.reason) == ("retain", reason)


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("panel_digest", "d" * 64, "incomparable_evidence"),
        ("policy_digest", "d" * 64, "incomparable_evidence"),
        ("model_id", "another-model", "incomparable_evidence"),
        ("data_checks", "failed", "failed_checks"),
        ("artifact_checks", "failed", "failed_checks"),
        ("predicted_rows", 23, "failed_checks"),
        ("expected_rows", 25, "incomparable_evidence"),
        ("task", "regression", "incomparable_evidence"),
    ],
)
def test_mixed_or_failed_evidence_blocks(field: str, value: Any, reason: str) -> None:
    p = policy()
    decision = assess_candidate(
        p,
        evaluation(p, **{field: value}),
        evaluation(p, 0.8, artifact_sha256="c" * 64),
        decided_at=AT,
        gain=gain(p),
    )
    assert (decision.status, decision.reason) == ("blocked", reason)


def test_invalid_reference_cannot_reset_baseline() -> None:
    p = policy()
    reference = evaluation(p, 0.8, artifact_sha256="c" * 64, data_checks="failed")
    assert (
        assess_candidate(p, evaluation(p), reference, decided_at=AT, gain=gain(p)).status
        == "blocked"
    )


def test_classification_maximizes_accuracy() -> None:
    p = policy("classification", metric="roc_auc", direction="maximize", calibrated=False)
    decision = assess_candidate(
        p,
        evaluation(p, 0.8),
        evaluation(p, 0.5, artifact_sha256="c" * 64),
        decided_at=AT,
        gain=gain(p, events=12),
    )
    assert decision.status == "eligible"


def test_disabled_clustering_and_insufficient_data() -> None:
    with pytest.raises(ValidationError, match="clustering"):
        policy("clustering")
    p = policy("clustering", mode="disabled")
    assert (
        assess_candidate(p, evaluation(p), evaluation(p), decided_at=AT).reason == "policy_disabled"
    )
    p = policy(minimum_rows=25)
    assert (
        assess_candidate(p, evaluation(p), evaluation(p), decided_at=AT).reason
        == "insufficient_rows"
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("score", float("nan")),
        ("score", float("inf")),
        ("score", -1.0),
        ("artifact_sha256", "not-a-digest"),
        ("trained_through", "2026-01-02T00:00:00Z"),
        ("evaluated_at", "2026-01-01T00:00:00Z"),
        ("evaluation_start", "2026-01-02T00:00:00"),
    ],
)
def test_invalid_evaluations_fail(field: str, value: Any) -> None:
    with pytest.raises(ValidationError):
        evaluation(policy(), **{field: value})


def test_decision_cannot_be_backdated() -> None:
    p = policy()
    with pytest.raises(ValueError, match="precede"):
        assess_candidate(
            p, evaluation(p), evaluation(p), decided_at=datetime(2026, 1, 1, tzinfo=UTC)
        )


def test_contradictory_decision_is_invalid() -> None:
    from ml_contracts import PromotionDecision

    p = policy()
    decision = assess_candidate(
        p, evaluation(p), evaluation(p, 0.8, artifact_sha256="c" * 64), decided_at=AT, gain=gain(p)
    )
    data = json.loads(decision.model_dump_json())
    data["status"] = "blocked"
    with pytest.raises(ValidationError, match="contradicts"):
        PromotionDecision.model_validate_json(json.dumps(data))


# -- D3 promotion test (architecture P2-2) --------------------------------------


def _compare(p: PromotionPolicy, estimate: GainEstimate | None) -> tuple[str, str]:
    """Status and reason of a 0.5-vs-0.8 MASE comparison under ``p`` with ``estimate``."""
    decision = assess_candidate(
        p,
        evaluation(p),
        evaluation(p, 0.8, artifact_sha256="c" * 64),
        decided_at=AT,
        gain=estimate,
    )
    return decision.status, decision.reason


def test_a_point_gain_without_a_confidence_bound_never_activates() -> None:
    """P2-2: one row and any point gain used to activate; now evidence is required."""
    p = policy()
    assert _compare(p, None) == ("blocked", "missing_gain_evidence")
    assert _compare(p, gain(p, 0.3, -0.01)) == ("retain", "gain_not_significant")
    assert _compare(p, gain(p, 0.3, 0.0)) == ("retain", "gain_not_significant")


def test_too_few_events_retain_the_incumbent() -> None:
    """P2-2: below ``min_events`` the candidate is kept out, however large its gain."""
    p = policy(min_events=25)
    assert _compare(p, gain(p)) == ("retain", "insufficient_events")
    p = policy(min_events=24)
    assert _compare(p, gain(p)) == ("eligible", "better_candidate")


def test_the_minimum_gain_applies_to_the_lower_bound() -> None:
    """P2-2: the bound, not the point estimate, must reach ``minimum_improvement``."""
    p = policy(minimum_improvement=0.1)
    assert _compare(p, gain(p, 0.3, 0.05)) == ("retain", "improvement_below_threshold")
    assert _compare(p, gain(p, 0.3, 0.1)) == ("eligible", "better_candidate")


def test_a_legacy_policy_is_read_unchanged_but_never_activates() -> None:
    """P2-2: a 0.1.0 policy keeps its bytes and digest and is blocked as policy_outdated."""
    legacy = {
        "policy_id": "accuracy-v1",
        "model_id": "demo",
        "task": "forecasting",
        "metric": "mase",
        "direction": "minimize",
        "minimum_improvement": 0.0,
        "minimum_rows": 1,
    }
    p = PromotionPolicy.model_validate_json(json.dumps(legacy))
    assert p.schema_version == "0.1.0" and p.min_events is None
    assert json.loads(p.model_dump_json()) == {
        "schema_version": "0.1.0",
        "kind": "policy",
        "mode": "automatic",
        **legacy,
    }
    assert _compare(p, None) == ("blocked", "policy_outdated")
    with pytest.raises(ValidationError, match="schema 0.2.0"):
        PromotionPolicy.model_validate_json(json.dumps({**legacy, "min_events": 5}))


def test_a_legacy_policy_digest_is_stable() -> None:
    """P2-2: new optional fields do not change what a stored 0.1.0 policy hashes to."""
    from ml_contracts import canonical_digest

    legacy: dict[str, JsonValue] = {
        "schema_version": "0.1.0",
        "kind": "policy",
        "policy_id": "accuracy-v1",
        "model_id": "demo",
        "task": "forecasting",
        "mode": "automatic",
        "metric": "mase",
        "direction": "minimize",
        "minimum_improvement": 0.0,
        "minimum_rows": 1,
    }
    p = PromotionPolicy.model_validate_json(json.dumps(legacy))
    # The digest 0.1.0 code computed: the canonical digest of exactly these keys.
    assert p.digest() == canonical_digest(legacy)


def test_a_current_policy_gets_the_safe_defaults() -> None:
    """P2-2: a 0.2.0 policy that leaves the test out gets 100 events, alpha 0.05, 1,000 draws."""
    p = PromotionPolicy.model_validate_json(
        json.dumps(
            {
                "schema_version": "0.2.0",
                "policy_id": "accuracy-v1",
                "model_id": "demo",
                "task": "regression",
                "metric": "mae",
                "direction": "minimize",
            }
        )
    )
    assert (p.min_events, p.alpha, p.bootstrap_resamples) == (100, 0.05, 1000)


@pytest.mark.parametrize(
    "calibrated,metric,valid",
    [
        (True, "log_loss", True),
        (True, "brier", True),
        (True, "roc_auc", False),
        (False, "roc_auc", True),
        (False, "log_loss", False),
        (None, "roc_auc", False),
        (False, "average_precision", False),
    ],
)
def test_a_classifier_is_compared_by_a_proper_metric(
    calibrated: bool | None, metric: str, valid: bool
) -> None:
    """P2-2 (D3): log-loss or Brier for calibrated probabilities, AUC otherwise."""
    direction = "maximize" if metric in ("roc_auc", "average_precision") else "minimize"
    changes = {"metric": metric, "direction": direction, "calibrated": calibrated}
    if valid:
        assert policy("classification", **changes).metric == metric
    else:
        with pytest.raises(ValidationError):
            policy("classification", **changes)


def test_new_metrics_and_gain_evidence_need_schema_0_2_0() -> None:
    """P2-2: 0.1.0 evaluations and decisions stay in their own vocabulary."""
    from ml_contracts import PromotionDecision

    p = policy("classification", metric="roc_auc", direction="maximize", calibrated=False)
    with pytest.raises(ValidationError, match="schema 0.2.0"):
        evaluation(p, schema_version="0.1.0")
    decision = assess_candidate(
        p,
        evaluation(p, 0.8),
        evaluation(p, 0.5, artifact_sha256="c" * 64),
        decided_at=AT,
        gain=gain(p, events=12),
    )
    data = json.loads(decision.model_dump_json())
    data["schema_version"] = "0.1.0"
    with pytest.raises(ValidationError, match="schema 0.2.0"):
        PromotionDecision.model_validate_json(json.dumps(data))
    with pytest.raises(ValidationError, match="lower confidence bound"):
        gain(p, 0.1, 0.2)
    with pytest.raises(ValueError, match="another metric"):
        assess_candidate(
            p,
            evaluation(p, 0.8),
            evaluation(p, 0.5, artifact_sha256="c" * 64),
            decided_at=AT,
            gain=gain(policy()),
        )


def test_gain_evidence_weaker_than_the_policy_is_not_accepted() -> None:
    """Greptile: a bound at alpha 0.49 or from 200 draws cannot pass a 0.05 / 1,000 policy."""
    p = policy()
    weak_alpha = gain(p).model_copy(update={"alpha": 0.49})
    few_draws = gain(p).model_copy(update={"resamples": 200})
    assert _compare(p, weak_alpha) == ("blocked", "missing_gain_evidence")
    assert _compare(p, few_draws) == ("blocked", "missing_gain_evidence")
    stricter = gain(p).model_copy(update={"alpha": 0.01, "resamples": 5000})
    assert _compare(p, stricter) == ("eligible", "better_candidate")


@pytest.mark.parametrize(
    "score,point,lower,units,events,outcome",
    [
        (0.501, 0.001, 0.0001, 300, 140, "improvement_below_threshold"),
        (0.501, 0.30, 0.25, 300, 140, "incomparable_evidence"),
        (0.8, 0.30, 0.25, 999, 900, "incomparable_evidence"),
        (0.8, 0.30, 0.25, 301, 140, "incomparable_evidence"),
        (0.8, 0.30, 0.25, 300, 151, "incomparable_evidence"),
        (0.8, 0.30, 0.25, 150, 150, "better_candidate"),  # every entity has both labels
        (0.8, 0.30, 0.25, 149, 150, "incomparable_evidence"),
        (0.8, 0.30, 0.25, 300, 0, "incomparable_evidence"),
        (0.8, 0.30, 0.25, 1, 1, "incomparable_evidence"),
    ],
)
def test_binary_panel(
    score: float, point: float, lower: float, units: int, events: int, outcome: str
) -> None:
    p = policy(
        "classification",
        metric="roc_auc",
        direction="maximize",
        calibrated=False,
        minimum_improvement=0.02,
        min_events=100,
    )
    rows = {"expected_rows": 300, "predicted_rows": 300}
    a = evaluation(p, score, **rows)
    b = evaluation(p, 0.5, artifact_sha256="c" * 64, **rows)
    result = assess_candidate(
        p, a, b, decided_at=AT, gain=gain(p, point, lower, events, units=units)
    )
    assert result.reason == outcome


def test_historical_impossible_count_stays_readable_but_cannot_qualify() -> None:
    from ml_contracts import PromotionDecision

    p = policy("classification", metric="roc_auc", direction="maximize", calibrated=False)
    a = evaluation(p, 0.8)
    b = evaluation(p, 0.5, artifact_sha256="c" * 64)
    result = assess_candidate(p, a, b, decided_at=AT, gain=gain(p, events=24))
    data = result.model_dump(mode="json")
    data.update(status="eligible", reason="better_candidate")
    historical = PromotionDecision.model_validate_json(json.dumps(data))
    # Digest of the same eligible receipt on 1.1.0.
    assert historical.digest() == "f480e9f06b39c9cb0722fbdb06ce240554d97120c40ddaa0ff614cbf5b0d17b2"
    assert (result.status, result.reason) == ("blocked", "incomparable_evidence")


@pytest.mark.parametrize("metric", ["roc_auc", "brier", "log_loss", "mae", "mase"])
def test_rounding_never_changes_a_threshold_side(metric: str) -> None:
    maximize = metric == "roc_auc"
    if metric in ("mae", "mase"):
        p = policy(
            "regression" if metric == "mae" else "forecasting",
            metric=metric,
            minimum_improvement=0.25,
        )
    else:
        p = policy(
            "classification",
            metric=metric,
            calibrated=not maximize,
            direction="maximize" if maximize else "minimize",
            minimum_improvement=0.25,
        )
    events = 12 if p.task == "classification" else 24

    def verdict(difference: float, point: float, lower: float) -> str:
        x, y = (difference, 0.0) if maximize else (0.0, difference)
        a, b = evaluation(p, x), evaluation(p, y, artifact_sha256="c" * 64)
        return assess_candidate(p, a, b, decided_at=AT, gain=gain(p, point, lower, events)).reason

    below = math.nextafter(0.25, 0.0)
    above = math.nextafter(0.25, 1.0)
    assert verdict(0.25, 0.25, 0.25) == "better_candidate"
    assert verdict(0.25, 0.25, below) == "improvement_below_threshold"
    assert verdict(above, 0.25, 0.25) == "better_candidate"
    assert verdict(below, 0.25, 0.25) == "incomparable_evidence"
    assert verdict(0.25, below, below) == "incomparable_evidence"
    assert verdict(0.25, 0.25, above) == "incomparable_evidence"
    assert verdict(0.25, 0.26, 0.25) == "incomparable_evidence"
    assert verdict(0.0, 0.0, 0.0) == "no_improvement"
    assert verdict(0.0, math.ulp(0.0), 0.0) == "incomparable_evidence"


def test_regression_counts_entities_and_flat_forecast_counts_scored_rows() -> None:
    p = policy("regression", metric="mae")
    assert _compare(p, gain(p, events=10, units=10))[0] == "eligible"
    assert _compare(p, gain(p, events=11, units=10))[0] == "blocked"
    assert _compare(p, gain(p, events=10, units=11))[0] == "blocked"
    p = policy()
    assert _compare(p, gain(p, units=2))[0] == "eligible"
    for events in (23, 99, 100):
        assert _compare(p, gain(p, events=events))[0] == "blocked"


def test_rolling_forecast_counts_only_included_series_once() -> None:
    from ml_contracts import ForecastEvaluationRecord, ForecastFold, SeriesForecastMetric

    p = policy()

    def record(sha: str, value: float) -> ForecastEvaluationRecord:
        return ForecastEvaluationRecord(
            model_id=p.model_id,
            run_id="run",
            policy_digest=p.digest(),
            artifact_sha256=sha * 64,
            panel_digest="b" * 64,
            score=value,
            expected_rows=24,
            predicted_rows=24,
            data_checks="passed",
            artifact_checks="passed",
            evaluated_at=AT,
            excluded_zero_scale_series=("flat",),
            folds=tuple(
                ForecastFold(
                    cutoff=AT - timedelta(days=i),
                    training_rows=24,
                    panel_digest="d" * 64,
                    evaluation_start=AT - timedelta(days=i, hours=-1),
                    evaluation_end=AT - timedelta(days=i - 1),
                    series=tuple(
                        SeriesForecastMetric(series_id=name, rows=6, scale=1.0, mase=value)
                        for name in ("a", "b")
                    ),
                )
                for i in (2, 1)
            ),
        )

    a, b = record("a", 0.5), record("c", 0.8)
    for units, events, status in ((2, 24, "eligible"), (3, 24, "blocked"), (2, 23, "blocked")):
        result = assess_candidate(p, a, b, decided_at=AT, gain=gain(p, events=events, units=units))
        assert result.status == status
