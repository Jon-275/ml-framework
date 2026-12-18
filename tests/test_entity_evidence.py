"""An account with repeated observations is one resampling unit in every decision."""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ml_adapters.registry import ReleaseRegistry
from ml_contracts import DatasetSpec, ModelContract, PromotionPolicy, canonical_digest
from ml_delivery.demo import demo_policy, synthetic_dataset
from ml_delivery.models import public_model, public_policy
from ml_delivery.public_data import freeze_public
from ml_delivery.releases import freeze_reference, promote_run
from ml_delivery.runner import run_experiment
from ml_delivery.tabular_runner import run_tabular
from ml_framework import promotion_evidence as evidence
from sklearn.metrics import roc_auc_score


def _panel() -> tuple[DatasetSpec, pd.DataFrame]:
    """Six accounts, identified by both segment and id, observed over 250 days."""
    spec, frame = synthetic_dataset()
    change = spec.model_dump()
    change["primary_key"] = ("segment", "account_id", "observed_at")
    change["entity_columns"] = ("segment", "account_id")
    change["split"]["strategy"] = "temporal"
    day, account = np.divmod(np.arange(1500), 6)
    label = account % 2
    good = np.where(day < 150, day % 10 != 0, account < 4)
    frame["account_id"] = account % 3
    frame["segment"] = np.where(account < 3, "north", "south")
    frame["observed_at"] = pd.Timestamp("2020-01-01", tz="UTC") + pd.to_timedelta(day, unit="D")
    frame["value"] = 0.0
    frame["usage"] = np.where(good, label, 1 - label).astype(float)
    frame["renewed"] = label
    return DatasetSpec.model_validate(change), frame.sample(frac=1, random_state=9)


@pytest.mark.parametrize("algorithm", ["logistic-regression", "ridge"])
def test_repeated_customers_cannot_clear_support_at_fit_or_release(
    tmp_path: Path, algorithm: str
) -> None:
    """Train twice and retry promotion. Neither automatic decision may count 300 entities."""
    spec, frame = _panel()
    snap = freeze_public(tmp_path, spec, frame, {}, datetime(2021, 1, 1, tzinfo=UTC))
    draft = public_model(spec, algorithm)
    policy = public_policy(draft)

    def fit(model: ModelContract, run: str) -> None:
        """Use the same row-weighted score for fit and promotion."""
        snapshot = snap["csv_snapshot"]
        if algorithm == "ridge":
            result = run_tabular(tmp_path, model, snapshot, run, policy)
            decision = result.decision
            assert result.validation_rows == 300
        else:
            binary = run_experiment(tmp_path, model, policy, snapshot, run)
            decision = binary.decision
            assert binary.validation_rows == 300
        assert decision and decision.gain
        assert decision.gain.units == 6
        assert decision.gain.events == (6 if algorithm == "ridge" else 3)
        assert decision.reason == "insufficient_events"

    fit(draft, "draft")
    model = freeze_reference(tmp_path, draft, policy, "draft")
    fit(model, "fit")
    receipt = promote_run(tmp_path, model, policy, "fit")
    assert receipt.decision and receipt.decision.gain
    assert receipt.decision.reason == "insufficient_events"
    assert receipt.decision.gain.units == 6
    assert promote_run(tmp_path, model, policy, "fit") == receipt
    assert not receipt.activated
    assert ReleaseRegistry(tmp_path / "control.sqlite").active(model.model_id) is None


@pytest.mark.parametrize("missing", [None, " ", np.nan])
def test_declared_entity_key_requires_every_component(missing: object) -> None:
    """Empty identifiers must never silently group otherwise distinct records."""
    rows = pd.DataFrame({"region": ["a", missing], "id": [1, 2]})
    with pytest.raises(ValueError, match="entity"):
        evidence.entity_keys(rows, ("region", "id"))


def test_missing_identifiers_or_mismatched_shapes_refuse_evidence() -> None:
    """Lengths and dimensions must match even when ids are optional."""
    y = np.array([1.0, 0.0])
    for entities in (["a"], ["a", " "], ["a", "b", "c"]):
        with pytest.raises(ValueError, match="entit"):
            evidence.tabular_gain(demo_policy(), y, y, 1 - y, {}, entities=entities)
    with pytest.raises(ValueError, match="align"):
        evidence.tabular_gain(demo_policy(), y, y[:, None], 1 - y, {})


def test_single_unit_refused_and_unique_units_match_old_bootstrap() -> None:
    """Unidentified panels keep row sampling. A single mixed account gives no confidence."""
    y = np.array([1.0, 0.0] * 4)
    args = (demo_policy(), y, y, 1 - y, None)
    assert evidence.tabular_gain(*args, entities=["a"] * 8) is None
    unique = [str(i) for i in range(8)]
    assert evidence.tabular_gain(*args, entities=unique) == evidence.tabular_gain(*args)


@pytest.mark.parametrize("metric", ["roc_auc", "mae", "brier", "log_loss"])
def test_unbalanced_histories_match_explicit_paired_expansion(metric: str) -> None:
    """Bootstrap by entire histories. Mixed-label accounts count once for each label."""
    template = demo_policy().model_dump()
    template["bootstrap_resamples"] = 200
    if metric == "mae":
        template.update(task="regression", direction="minimize", calibrated=None)
    elif metric in ("brier", "log_loss"):
        template.update(direction="minimize", calibrated=True)
    template["metric"] = metric
    policy = PromotionPolicy.model_validate(template)
    y = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0])
    cand = np.array([0.9, 0.9, 0.1, 0.1, 0.3, 0.7, 0.7])
    ref = np.array([0.7, 0.7, 0.5, 0.9, 0.5, 0.5, 0.4])
    entities = ["a", "b", "b", "c", "a", "b", "a"]
    result = evidence.tabular_gain(policy, y, cand, ref, {}, entities=entities)
    assert result and result.units == 3
    assert result.events == (3 if metric == "mae" else 2)
    assert result.gain == pytest.approx(
        (evidence.score(metric, y, cand) - evidence.score(metric, y, ref))
        * (1 if metric == "roc_auc" else -1)
    )
    seed = int(canonical_digest({"bootstrap": {}})[:16], 16)
    gains: list[float] = []
    for draw in np.random.default_rng(seed).integers(0, 3, size=(200, 3)):
        rows = np.concatenate([np.flatnonzero(np.array(entities) == "abc"[i]) for i in draw])
        if metric == "roc_auc":
            if len(np.unique(y[rows])) < 2:
                continue
            gains.append(roc_auc_score(y[rows], cand[rows]) - roc_auc_score(y[rows], ref[rows]))
        else:
            gains.append(
                evidence.score(metric, y[rows], ref[rows])
                - evidence.score(metric, y[rows], cand[rows])
            )
    assert result.lower_bound == pytest.approx(min(result.gain, np.quantile(gains, 0.05)))


def test_record_usable_draws() -> None:
    y = np.array([0.0, 1.0])
    policy = demo_policy().model_copy(update={"bootstrap_resamples": 200})
    usable: list[int] = []
    gain = evidence.tabular_gain(
        policy, y, y, 1 - y, "panel", entities=("a", "b"), record_usable=usable.append
    )
    samples = np.random.default_rng(evidence._seed("panel")).integers(0, 2, size=(200, 2))
    assert gain and usable == [int(np.sum(samples[:, 0] != samples[:, 1]))]
