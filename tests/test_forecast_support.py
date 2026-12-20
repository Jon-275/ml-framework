"""Guard the advisory forecast recommendation without changing legacy decisions."""

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from random import Random

import numpy as np
import pandas as pd
import pytest
from examples.sparse_series import END, FIRST, POLICY, _record, panels, support_reviews
from ml_adapters import authority
from ml_adapters.forecast_predictions import ForecastStore
from ml_adapters.registry import ActiveModel, ReleaseRegistry
from ml_contracts import (
    ForecastEvaluationRecord,
    PromotionDecision,
    RetrainingConfig,
    assess_candidate,
)
from ml_delivery.cli import main
from ml_delivery.forecast_demo import forecast_model, forecast_policy, synthetic_panel
from ml_delivery.forecast_runner import run_forecast
from ml_delivery.public_data import freeze_public
from ml_delivery.releases import freeze_reference, promote_run, require_forecast_support, rollback
from ml_delivery.scheduling import Scheduler, ScheduleSpec
from ml_framework.forecasting import BacktestPlan
from ml_framework.promotion_evidence import ForecastSupportPlan, forecast_gain, review_forecast


def plan_for(
    candidate: ForecastEvaluationRecord, reference: ForecastEvaluationRecord
) -> ForecastSupportPlan:
    """Use the fixed synthetic schedule independent of observed scores."""
    return ForecastSupportPlan(
        policy_digest=POLICY.digest(),
        candidate_sha256=candidate.artifact_sha256,
        reference_sha256=reference.artifact_sha256,
        series=tuple(f"s{i}" for i in range(len(candidate.folds[0].series))),
        windows=tuple(
            (t, t + timedelta(hours=1), t + timedelta(hours=24))
            for t in (FIRST + timedelta(days=i) for i in range(3))
        ),
        horizon=24,
        min_series=4,
        dependence="independent",
    )


def control(
    value: float, n: int = 4
) -> tuple[ForecastEvaluationRecord, ForecastEvaluationRecord, PromotionDecision]:
    """Keep all three origins together in each independent series."""
    a, b = _record((value,) * n, "control"), _record((1.0,) * n, "control")
    gain = forecast_gain(
        POLICY,
        np.full(n, value),
        np.ones(n),
        a.expected_rows,
        {"panel": a.panel_digest, "candidate": a.artifact_sha256, "reference": b.artifact_sha256},
    )
    return a, b, assess_candidate(POLICY, a, b, decided_at=END, gain=gain)


def test_all_sparse_recommendations_withheld_without_changing_decisions() -> None:
    """The one favorable legacy decision remains readable along with all scores."""
    statuses = []
    for (_, a, b, legacy), expected in zip(panels(), support_reviews(), strict=True):
        before = legacy.model_dump_json()
        plan = plan_for(a, b)
        result = review_forecast(
            plan,
            POLICY,
            a,
            b,
            legacy,
            expected_plan=plan.digest(),
            expected_decision=legacy.digest(),
        )
        assert result == expected
        assert result.status == "withheld"
        assert result.blockers == ("insufficient independent series",)
        assert (result.events, result.series, result.minimum) == (216, 3, 4)
        assert (result.candidate_score, result.reference_score) == (a.score, b.score)
        assert legacy.gain and result.legacy_lower_bound == legacy.gain.lower_bound
        assert result.gain == legacy.gain.gain
        assert legacy.model_dump_json() == before
        statuses.append(result.legacy_status)
    assert len(statuses) == 8 and statuses.count("eligible") == 1


@pytest.mark.parametrize(
    ("value", "status"), [(0.5, "recommend"), (1.5, "retain"), (0.99, "retain")]
)
def test_support_does_not_override_policy(value: float, status: str) -> None:
    """At the floor the original gain test still decides the recommendation."""
    a, b, legacy = control(value)
    plan = plan_for(a, b)
    report = review_forecast(
        plan, POLICY, a, b, legacy, expected_plan=plan.digest(), expected_decision=legacy.digest()
    )
    assert report.status == status and not report.blockers
    assert report.events == 288 and report.series == 4 and report.excluded_series == 0
    assert report.legacy_reason == legacy.reason


@pytest.mark.parametrize("dependence", ["unknown", "cross_series", "common_shock"])
def test_dependence_withholds_even_a_large_gain(dependence: str) -> None:
    """A count cannot establish the sampling design."""
    a, b, legacy = control(0.5)
    plan = plan_for(a, b).model_copy(update={"dependence": dependence})
    report = review_forecast(
        plan, POLICY, a, b, legacy, expected_plan=plan.digest(), expected_decision=legacy.digest()
    )
    assert report.status == "withheld"
    assert report.blockers == ("unsupported dependence",)
    assert report.gain == 0.5


def test_pin_rule_and_completed_evidence_separately() -> None:
    """Reject substituted artifacts, altered scores, threshold changes and bad input types."""
    a, b, d = control(0.5)
    plan = plan_for(a, b)
    value: object
    for field, value in (
        ("min_series", 3),
        ("dependence", "unknown"),
        ("horizon", 48),
        ("candidate_sha256", "c" * 64),
    ):
        changed = plan.model_copy(update={field: value})
        with pytest.raises(ValueError):
            review_forecast(
                changed, POLICY, a, b, d, expected_plan=plan.digest(), expected_decision=d.digest()
            )
    for field, value in (
        ("min_series", True),
        ("min_series", 1),
        ("series", ("a", "a")),
        ("series", (" ",)),
        ("dependence", "iid"),
    ):
        with pytest.raises(ValueError):
            ForecastSupportPlan.model_validate(plan.model_copy(update={field: value}))
    assert d.gain
    edited = d.model_copy(update={"gain": d.gain.model_copy(update={"lower_bound": 0.25})})
    with pytest.raises(ValueError):
        review_forecast(
            plan, POLICY, a, b, edited, expected_plan=plan.digest(), expected_decision=d.digest()
        )
    for field, value in (
        ("panel_digest", "b" * 64),
        ("artifact_sha256", "a" * 64),
        ("predicted_rows", 50),
    ):
        changed_record = a.model_copy(update={field: value})
        with pytest.raises(ValueError):
            review_forecast(
                plan,
                POLICY,
                changed_record,
                b,
                d,
                expected_plan=plan.digest(),
                expected_decision=d.digest(),
            )


def test_refuse_disagreement_between_declared_and_observed_panel() -> None:
    """Correctly pinned but mismatched declarations cannot clear a review."""
    a, b, d = control(0.5)
    plan = plan_for(a, b)
    for field, value in (
        ("horizon", 12),
        ("series", ("s0", "s1", "s2", "s4")),
        ("reference_sha256", "a" * 64),
        ("policy_digest", "b" * 64),
        ("windows", plan.windows[:2]),
    ):
        other = plan.model_copy(update={field: value})
        with pytest.raises(ValueError):
            review_forecast(
                other, POLICY, a, b, d, expected_plan=other.digest(), expected_decision=d.digest()
            )


def test_recheck_lower_bound_even_on_a_linked_decision() -> None:
    """A policy verdict alone cannot authenticate a substituted interval."""
    a, b, d = control(0.5)
    plan = plan_for(a, b)
    assert d.gain
    for edits in ({"gain": 0.75}, {"lower_bound": 0.25}, {"units": 5}, {"events": 999}):
        estimate = d.gain.model_copy(update=edits)
        edited = assess_candidate(POLICY, a, b, decided_at=END, gain=estimate)
        with pytest.raises(ValueError):
            review_forecast(
                plan,
                POLICY,
                a,
                b,
                edited,
                expected_plan=plan.digest(),
                expected_decision=edited.digest(),
            )


def test_exclusions_and_single_series_do_not_supply_independent_units() -> None:
    """Excluded series cannot inflate support. A missing bound keeps scores visible."""
    for n in (1, 3):
        a, b, d = control(0.5, n)
        excluded = tuple(f"s{i}" for i in range(n, 4))
        a = a.model_copy(update={"excluded_zero_scale_series": excluded})
        b = b.model_copy(update={"excluded_zero_scale_series": excluded})
        d = assess_candidate(POLICY, a, b, decided_at=END, gain=d.gain)
        plan = plan_for(a, b).model_copy(update={"series": ("s0", "s1", "s2", "s3")})
        result = review_forecast(
            plan, POLICY, a, b, d, expected_plan=plan.digest(), expected_decision=d.digest()
        )
        assert (
            result.status == "withheld" and result.series == n and result.excluded_series == 4 - n
        )
        assert result.gain == 0.5 and result.events == n * 72
        assert ("missing gain evidence" in result.blockers) == (n == 1)


def test_overlapping_horizons_withhold_a_recommendation() -> None:
    """Withhold even if both records and the plan explicitly agree on duplicate target hours."""
    a, b, d = control(0.5)
    middle = a.folds[1]
    shift = timedelta(hours=1)
    changes = dict(
        cutoff=middle.cutoff - shift,
        evaluation_start=middle.evaluation_start - shift,
        evaluation_end=middle.evaluation_end - shift,
    )

    def shift_origin(record: ForecastEvaluationRecord) -> ForecastEvaluationRecord:
        """Move the middle target window one hour earlier on both sides."""
        x, y, z = record.folds
        return record.model_copy(update={"folds": (x, y.model_copy(update=changes), z)})

    a, b = shift_origin(a), shift_origin(b)
    d = assess_candidate(POLICY, a, b, decided_at=END, gain=d.gain)
    plan = plan_for(a, b).model_copy(
        update={"windows": tuple((f.cutoff, f.evaluation_start, f.evaluation_end) for f in a.folds)}
    )
    result = review_forecast(
        plan, POLICY, a, b, d, expected_plan=plan.digest(), expected_decision=d.digest()
    )
    assert result.status == "withheld" and result.blockers == ("overlapping horizons",)


@pytest.mark.parametrize("field", ["alpha", "bootstrap_resamples"])
def test_review_uses_effective_policy_defaults(field: str) -> None:
    """An explicit null setting uses the same default at decision and review."""
    from ml_contracts import PromotionPolicy

    policy = PromotionPolicy.model_validate({**POLICY.model_dump(), field: None})
    a, b, _ = control(0.5)
    a = a.model_copy(update={"policy_digest": policy.digest()})
    b = b.model_copy(update={"policy_digest": policy.digest()})
    plan = plan_for(a, b).model_copy(update={"policy_digest": policy.digest()})
    estimate = forecast_gain(
        policy,
        np.full(4, 0.5),
        np.ones(4),
        a.expected_rows,
        {"panel": a.panel_digest, "candidate": a.artifact_sha256, "reference": b.artifact_sha256},
    )
    decision = assess_candidate(policy, a, b, decided_at=END, gain=estimate)
    result = review_forecast(
        plan,
        policy,
        a,
        b,
        decision,
        expected_plan=plan.digest(),
        expected_decision=decision.digest(),
    )
    assert result.status == "recommend"


def test_support_cannot_be_omitted_at_registry_commit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reopen between retries and challenge both the service and transactional gate."""

    spec, frame = synthetic_panel(2, 480)
    frame["load_kw"] = frame.groupby("series_id").cumcount().astype(float)
    draft = forecast_model(spec, "naive")
    policy = forecast_policy(min_events=10)
    plan = BacktestPlan(audit_steps=168)
    snap = freeze_public(tmp_path, spec, frame, {}, frame.model_time.max().to_pydatetime())[
        "database_snapshot"
    ]
    series = ("meter-000", "meter-001")
    args = (tmp_path, draft, policy, plan)
    rule = require_forecast_support(*args, series=series, min_series=4, dependence="independent")
    run_forecast(tmp_path, draft, policy, snap, "base", plan)
    model = freeze_reference(tmp_path, draft, policy, "base")
    run = run_forecast(tmp_path, model, policy, snap, "fit", plan)
    assert run.decision.status == "eligible"
    read = ForecastStore.read
    reads = 0

    def changed(store: ForecastStore, name: str, version: str, run_id: str) -> pd.DataFrame:
        """Tamper with the issue grid only after pinning it."""
        nonlocal reads
        reads += 1
        rows = read(store, name, version, run_id)
        return rows.assign(horizon_step=1) if reads == 3 else rows

    with monkeypatch.context() as patch:
        patch.setattr(ForecastStore, "read", changed)
        with pytest.raises(ValueError, match="panel"):
            promote_run(tmp_path, model, policy, "fit")
    receipt = promote_run(tmp_path, model, policy, "fit")
    assert not receipt.activated and not receipt.active and receipt.candidate
    assert receipt.decision and receipt.decision.status == "eligible"
    assert receipt.support and receipt.support.rule_digest == rule.digest()
    assert receipt.support.status == "withheld"
    assert receipt.support.blockers == ("insufficient independent series",)
    after = ActiveModel(
        model_id=model.model_id,
        generation=1,
        release_id=receipt.candidate.release_id,
        predecessor_id=None,
    )
    forged = receipt.model_copy(update={"activated": True, "active": after, "operation_id": "bad"})
    attacks = ["retry", "strip", "public", "force", "weaken", "old-writer"] * 2
    Random(322).shuffle(attacks)
    for attack in attacks:
        registry = ReleaseRegistry(tmp_path / "control.sqlite")
        if attack == "retry":
            assert promote_run(tmp_path, model, policy, "fit") == receipt
        elif attack == "old-writer":
            with registry.journal._connect() as db, pytest.raises(sqlite3.IntegrityError):
                db.execute(
                    "INSERT INTO release_events VALUES(?,?,?)",
                    ("bad", "bad", forged.model_dump_json(exclude={"support"})),
                )
        else:
            with pytest.raises(ValueError, match="support|comparison service"):
                if attack == "public":
                    registry.apply(forged, "bad", None, policy=policy)
                elif attack == "weaken":
                    require_forecast_support(
                        *args, series=series, min_series=2, dependence="independent"
                    )
                else:
                    bad = (
                        forged if attack == "force" else forged.model_copy(update={"support": None})
                    )
                    registry._commit(
                        bad,
                        "bad",
                        None,
                        policy=policy,
                        recomputed=True,
                        reviewed_support=bad.digest(),
                    )
        assert not registry.active(model.model_id)
        assert not registry.receipt("bad", "bad")
    with registry.journal._connect() as db:
        assert db.execute("SELECT count(*) FROM release_events").fetchone() == (1,)
    model_path, policy_path = tmp_path / "model.json", tmp_path / "policy.json"
    model_path.write_text(model.model_dump_json())
    policy_path.write_text(policy.model_dump_json())
    assert (
        main(
            [
                "--workspace",
                str(tmp_path),
                "activate",
                "--model",
                str(model_path),
                "--policy",
                str(policy_path),
                "--run-id",
                "fit",
                "--operation-id",
                "manual",
            ]
        )
        == 0
    )
    outcome = json.loads(capsys.readouterr().out)
    assert not outcome["activated"] and outcome["support"]["status"] == "withheld"
    assert not registry.active(model.model_id)
    with registry.journal._connect() as db:
        db.execute("DELETE FROM forecast_rules")
    with pytest.raises(ValueError, match="support"):
        promote_run(tmp_path, model, policy, "fit", "after-loss")


@pytest.mark.parametrize("legacy", [False, True])
def test_rollback_requires_original_review(tmp_path: Path, legacy: bool) -> None:
    """Earlier unreviewed activations can still be read and compared, never restored."""
    spec, frame = synthetic_panel(4, 480)
    frame["load_kw"] = frame.groupby("series_id").cumcount().astype(float)
    draft = forecast_model(spec, "naive", windows=2)
    policy = forecast_policy(min_events=10)
    plan = BacktestPlan(audit_steps=24)
    series = tuple(sorted(frame.series_id.unique()))
    initial = frame[frame.load_kw < 408]
    snap = freeze_public(
        tmp_path, spec, initial, {"index": 0}, initial.model_time.max().to_pydatetime()
    )["database_snapshot"]
    if not legacy:
        require_forecast_support(
            tmp_path, draft, policy, plan, series=series, min_series=4, dependence="independent"
        )
    run_forecast(tmp_path, draft, policy, snap, "base", plan)
    model = freeze_reference(tmp_path, draft, policy, "base")
    run_forecast(tmp_path, model, policy, snap, "first", plan)
    first = promote_run(tmp_path, model, policy, "first")
    assert first.active and first.activated
    before = first.model_dump_json()
    assert ('"support"' not in before) == legacy
    require_forecast_support(
        tmp_path, model, policy, plan, series=series, min_series=4, dependence="independent"
    )
    assert promote_run(tmp_path, model, policy, "first").model_dump_json() == before
    if legacy:
        with pytest.raises(ValueError, match="new run"):
            promote_run(tmp_path, model, policy, "first", "reuse")
    new = freeze_public(
        tmp_path, spec, frame, {"index": 1}, frame.model_time.max().to_pydatetime()
    )["database_snapshot"]
    run = run_forecast(tmp_path, model, policy, new, "second", plan)
    registry = ReleaseRegistry(tmp_path / "control.sqlite")
    with registry.journal._connect() as db:
        db.execute(
            "UPDATE runs SET result_json=json_set(result_json, "
            "'$.candidate.folds[0].panel_digest',?) WHERE run_id='second'",
            ("a" * 64,),
        )
    with pytest.raises(ValueError, match="support"):
        promote_run(tmp_path, model, policy, "second")
    assert registry.active(model.model_id) == first.active
    with registry.journal._connect() as db:
        db.execute("UPDATE runs SET result_json=? WHERE run_id='second'", (run.model_dump_json(),))
    second = promote_run(tmp_path, model, policy, "second")
    assert second.active and second.activated and second.active.generation == 2
    assert second.support and second.support.status == "recommend" and second.support.series == 4
    assert second.reference_evaluation and first.candidate
    assert second.reference_evaluation.artifact_sha256 == first.candidate.artifact_sha256
    assert second.reference_evaluation.panel_digest == run.candidate.panel_digest
    assert second.support.plan.reference_sha256 != run.baseline.artifact_sha256
    registry = ReleaseRegistry(tmp_path / "control.sqlite")
    if legacy:
        with pytest.raises(ValueError, match="prior forecast support"):
            rollback(tmp_path, model.model_id, "restore")
        assert registry.active(model.model_id) == second.active
    else:
        restored = rollback(tmp_path, model.model_id, "restore")
        assert restored.active and restored.active.release_id == first.active.release_id
        assert rollback(tmp_path, model.model_id, "restore") == restored
        with registry.journal._connect() as db:
            db.execute("DELETE FROM forecast_pins WHERE operation='second'")
        with pytest.raises(ValueError, match="support"):
            rollback(tmp_path, model.model_id, "redo")
        assert registry.active(model.model_id) == restored.active
        with registry.journal._connect() as db:
            db.execute("DELETE FROM forecast_pins WHERE operation='restore'")
        with pytest.raises(ValueError, match="support"):
            rollback(tmp_path, model.model_id, "restore")


def test_scheduled_withholding_survives_lost_ack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A restart after recording the refusal replays it without a second fit."""
    spec, frame = synthetic_panel(2, 480)
    frame["load_kw"] = frame.groupby("series_id").cumcount().astype(float)
    draft = forecast_model(spec, "naive", windows=2)
    plan = BacktestPlan(audit_steps=24)
    policy = forecast_policy(min_events=10)
    require_forecast_support(
        tmp_path,
        draft,
        policy,
        plan,
        series=("meter-000", "meter-001"),
        min_series=4,
        dependence="independent",
    )
    source = freeze_public(tmp_path, spec, frame, {}, frame.model_time.max().to_pydatetime())[
        "database_snapshot"
    ]
    due = datetime(2020, 1, 17, tzinfo=UTC)
    schedule = ScheduleSpec(
        schedule_id="check",
        model=draft,
        policy=policy,
        source_snapshot=source,
        starts_at=due,
        timezone="UTC",
        local_hour=0,
        mode="historical-replay",
        forecast_plan=plan,
        retraining=RetrainingConfig(min_samples=1, backoff_jitter=0),
    )
    now = datetime(2026, 3, 1, tzinfo=UTC)
    scheduler = Scheduler(tmp_path, clock=lambda: now)
    snapshot = scheduler._snapshot(schedule, due)
    assert snapshot
    run_forecast(tmp_path, draft, policy, snapshot, "base", plan)
    model = freeze_reference(tmp_path, draft, policy, "base")
    scheduler.register(schedule.model_copy(update={"model": model}))
    checkpoint = scheduler.checkpoint

    def interrupt(key: str, stage: str, snapshot_id: str | None = None) -> None:
        if stage == "activation_recorded":
            raise RuntimeError("lost ack")
        checkpoint(key, stage, snapshot_id)

    monkeypatch.setattr(scheduler, "checkpoint", interrupt)
    first = scheduler.tick(due)[0]
    assert first["state"] == "failed"
    now += timedelta(seconds=schedule.retraining.backoff_initial_seconds)
    second = Scheduler(tmp_path, clock=lambda: now).tick(due)[0]
    event = second["release"]
    assert isinstance(event, dict) and not event["activated"]
    assert event["support"]["blockers"] == ["insufficient independent series"]
    assert event["decision"]["status"] == "eligible"
    registry = ReleaseRegistry(tmp_path / "control.sqlite")
    assert not registry.active(model.model_id)
    key = first["occurrence_id"]
    assert isinstance(key, str) and registry.journal.status(key)["attempts"] == 1
    with registry.journal._connect() as db:
        assert db.execute("SELECT count(*) FROM release_events").fetchone() == (1,)


def test_support_cannot_grant_enrolled_authority(tmp_path: Path) -> None:
    """Even a strong independent pair remains outside enrolled tabular approval."""
    spec, frame = synthetic_panel(4, 360)
    frame["load_kw"] = frame.groupby("series_id").cumcount().astype(float)
    draft = forecast_model(spec, "naive")
    policy = forecast_policy(min_events=10)
    plan = BacktestPlan(audit_steps=24)
    authority.enroll(tmp_path, draft.model_id)
    require_forecast_support(
        tmp_path,
        draft,
        policy,
        plan,
        series=tuple(sorted(frame.series_id.unique())),
        min_series=4,
        dependence="independent",
    )
    snap = freeze_public(tmp_path, spec, frame, {}, frame.model_time.max().to_pydatetime())[
        "database_snapshot"
    ]
    run_forecast(tmp_path, draft, policy, snap, "base", plan)
    model = freeze_reference(tmp_path, draft, policy, "base")
    run = run_forecast(tmp_path, model, policy, snap, "candidate", plan)
    assert run.decision.status == "eligible"
    with pytest.raises(ValueError, match="tabular"):
        promote_run(tmp_path, model, policy, "candidate")
    assert not ReleaseRegistry(tmp_path / "control.sqlite").active(model.model_id)


def test_registry_reconstructs_actual_incumbent_losses(tmp_path: Path) -> None:
    """A fresh digest and a consistent bootstrap cannot authenticate an invented loss."""
    from ml_adapters import forecast_support

    spec, frame = synthetic_panel(4, 480)
    frame["load_kw"] = frame.groupby("series_id").cumcount().astype(float)
    model = forecast_model(spec, "naive", windows=2)
    policy = forecast_policy(min_events=10)
    plan = BacktestPlan(audit_steps=24)
    rule = require_forecast_support(
        tmp_path,
        model,
        policy,
        plan,
        series=tuple(sorted(frame.series_id.unique())),
        min_series=4,
        dependence="independent",
    )

    def snapshot(i: int) -> str:
        return freeze_public(
            tmp_path, spec, frame, {"i": i}, frame.model_time.max().to_pydatetime()
        )["database_snapshot"]

    start = snapshot(1)
    run_forecast(tmp_path, model, policy, start, "draft", plan)
    model = freeze_reference(tmp_path, model, policy, "draft")
    run_forecast(tmp_path, model, policy, start, "one", plan)
    first = promote_run(tmp_path, model, policy, "one")
    assert first.active and first.candidate
    # The two bundles still predict the last observation of each training window.
    # The first forecast changes from 407 to 507 while the second stays at 431.
    frame.loc[frame.load_kw < 408, "load_kw"] += 100
    run_forecast(tmp_path, model, policy, snapshot(2), "two", plan)
    receipt = promote_run(tmp_path, model, policy, "two")
    assert receipt.support and receipt.candidate and receipt.decision
    assert receipt.support.status == "retain" and not receipt.activated
    candidate = receipt.candidate.evaluation
    reference = receipt.reference_evaluation
    assert isinstance(candidate, ForecastEvaluationRecord)
    assert isinstance(reference, ForecastEvaluationRecord)
    assert reference.artifact_sha256 == first.candidate.artifact_sha256 != candidate.artifact_sha256
    # The first fold has mean absolute errors 87.5 and 12.5 on scale 24.
    # Both have mean 12.5 in fold two, with 24 lag differences across the jump.
    scale = (384 * 24 + 24 * 76) / 408
    assert candidate.score == pytest.approx((87.5 / 24 + 12.5 / scale) / 2)
    assert reference.score == pytest.approx((12.5 / 24 + 12.5 / scale) / 2)
    fabricated = candidate.score + 1.0
    folds = tuple(
        f.model_copy(
            update={"series": tuple(m.model_copy(update={"mase": fabricated}) for m in f.series)}
        )
        for f in reference.folds
    )
    altered = reference.model_copy(update={"score": fabricated, "folds": folds})
    gain = forecast_gain(
        policy,
        np.full(4, candidate.score),
        np.full(4, fabricated),
        candidate.expected_rows,
        {
            "panel": candidate.panel_digest,
            "candidate": candidate.artifact_sha256,
            "reference": reference.artifact_sha256,
        },
    )
    decision = assess_candidate(
        policy, candidate, altered, decided_at=receipt.decision.decided_at, gain=gain
    )
    evidence = forecast_support.assess(
        rule,
        receipt.support.plan,
        receipt.support.run_digest,
        candidate,
        altered,
        decision,
        receipt.support.plan.digest(),
        decision.digest(),
    )
    assert evidence.status == "recommend"
    active = ActiveModel(
        model_id=model.model_id,
        generation=2,
        release_id=receipt.candidate.release_id,
        predecessor_id=first.active.release_id,
    )
    forged = receipt.model_copy(
        update={
            "operation_id": "substitute",
            "activated": True,
            "active": active,
            "support": evidence,
            "decision": decision,
            "reference_evaluation": altered,
        }
    )
    registry = ReleaseRegistry(tmp_path / "control.sqlite")
    with pytest.raises(ValueError, match="forecast pair"):
        registry._commit(
            forged,
            "bad",
            first.active,
            policy=policy,
            recomputed=True,
            reviewed_support=forged.digest(),
        )
    assert registry.active(model.model_id) == first.active
    assert not registry.receipt("substitute", "bad")
    with registry.journal._connect() as db:
        assert not db.execute("SELECT 1 FROM forecast_pins WHERE operation='substitute'").fetchone()
