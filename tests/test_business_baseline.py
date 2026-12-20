"""Regression checks for a fixed-capacity historical comparison."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ml_delivery.business_baseline import Outcome, Ranking, Selection, freeze_selection, review

START = datetime(2025, 1, 1, tzinfo=UTC)
END = START + timedelta(days=90)
PLAN = Selection(
    cutoff=START,
    window_end=END,
    capacity=2,
    rule_version="rule-v1",
    candidate_version="model-v1",
    rankings=tuple(
        Ranking(entity=k, available_at=START, reference=r, candidate=c)
        for k, r, c in (("c", 0.1, 0.8), ("b", 0.7, 0.7), ("a", 0.8, 0.7), ("d", 0.2, 0.2))
    ),
)
LABELS = tuple(
    Outcome(entity=k, cutoff=START, window_end=END, lost=k in ("a", "c"), mature_at=END)
    for k in "abcd"
)


@settings(max_examples=15)
@given(st.lists(st.sampled_from(["retry", "interrupt", "reverse"]), min_size=1, max_size=8))
def test_published_ranking_survives_retries(actions: list[str]) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        labels = LABELS
        for action in actions:
            if action == "interrupt":
                with patch("os.link", side_effect=OSError), pytest.raises(OSError):
                    freeze_selection(root, PLAN)
            elif action == "retry":
                assert freeze_selection(root, PLAN) == PLAN.digest()
            else:
                labels = labels[::-1]
        digest = freeze_selection(root, PLAN)
        result = review(root, digest, labels, observed_through=END)
        assert result == review(root, digest, LABELS, observed_through=END)
        assert result.reference.hits == 1 and result.reference.precision == 0.5
        assert result.reference.loss_share_found == 0.5
        assert result.candidate.hits == 2 and result.candidate.precision == 1
        assert result.candidate.loss_share_found == 1
        assert result.capacity == 2 and result.entities == 4 and result.losses == 2
        assert result.exclusions == 0 and result.authorized is False


def test_selection_is_bound_before_labels(tmp_path: Path) -> None:
    key = freeze_selection(tmp_path, PLAN)
    path = next(tmp_path.rglob(key))
    first, *others = PLAN.rankings
    for change in (
        {"rule_version": "rule-v2"},
        {"candidate_version": "model-v2"},
        {"capacity": 1},
        {"rankings": (first.model_copy(update={"reference": 0.11}), *others)},
        {"rankings": (first.model_copy(update={"candidate": 0.81}), *others)},
    ):
        path.write_text(PLAN.model_copy(update=change).model_dump_json())
        with pytest.raises(ValueError):
            review(tmp_path, key, LABELS, observed_through=END)
        with pytest.raises(ValueError):
            freeze_selection(tmp_path, PLAN)


def test_require_complete_available_scores(tmp_path: Path) -> None:
    first, *others = PLAN.rankings
    for change in (
        {"rankings": (first, first)},
        {"rankings": (first.model_copy(update={"available_at": END}), *others)},
        {"capacity": 5},
        {"capacity": 0},
        {"cutoff": END},
    ):
        with pytest.raises(ValueError):
            freeze_selection(tmp_path, PLAN.model_copy(update=change))


def test_exact_outcome_identity_and_maturity(tmp_path: Path) -> None:
    key = freeze_selection(tmp_path, PLAN)
    first, *others = LABELS
    for rows in (
        LABELS[:-1],
        (*LABELS, first),
        (first.model_copy(update={"entity": "e"}), *others),
        (first.model_copy(update={"cutoff": END}), *others),
        (first.model_copy(update={"window_end": START}), *others),
        (first.model_copy(update={"mature_at": START}), *others),
        (first.model_copy(update={"mature_at": END + timedelta(days=1)}), *others),
    ):
        with pytest.raises(ValueError):
            review(tmp_path, key, rows, observed_through=END)
    with pytest.raises(ValueError):
        review(tmp_path, key, LABELS, observed_through=END.replace(tzinfo=None))
    none = tuple(row.model_copy(update={"lost": False}) for row in LABELS)
    result = review(tmp_path, key, none, observed_through=END)
    assert result.reference.loss_share_found is None and result.candidate.loss_share_found is None
    assert result.candidate.precision == 0


@pytest.mark.parametrize("row", [PLAN.rankings[0], LABELS[0]])
def test_reject_submicrosecond_score_and_label_times(row: Ranking | Outcome) -> None:
    field = "available_at" if isinstance(row, Ranking) else "mature_at"
    stamp = row.model_dump(mode="json")[field]
    raw = row.model_dump_json().replace(
        f'"{field}":"{stamp}"', f'"{field}":"{stamp[:-1]}.0000009Z"'
    )
    with pytest.raises(ValueError, match="six fractional digits"):
        type(row).model_validate_json(raw)


def test_legacy_ranking_receipts(tmp_path: Path) -> None:
    # Frozen at fbbc745 before sharing the ranking and metrics helpers.
    key = freeze_selection(tmp_path, PLAN)
    assert key == "81062cb7e2583ecbfa8d26e7c40cda8649c5a9a8bc0bc670dfacab34238046eb"
    result = review(tmp_path, key, LABELS, observed_through=END)
    assert result.digest() == "7358410f6c9561138cb8ab51c51da0fcfbddd58ea23a0dab5c794ffc6893372c"


def test_segmented_windows_retain_unscored_and_repeat_controls() -> None:
    from examples.replay_opportunities import synthetic_windows

    result = synthetic_windows()
    assert result["authorized"] is False
    for endpoint in ("conversion", "renewal", "churn"):
        first, second, late = result[endpoint]
        assert first["scored"] == 4 and first["unscored"] == 1
        assert first["selection"]["overlap"] == 1
        assert first["selection"]["candidate"]["precision"] == 1
        assert first["selection"]["reference"]["precision"] == 0.5
        assert first["selection"]["candidate"]["brier"] > first["selection"]["reference"]["brier"]
        assert second["repeated"] == 2 and second["inactive"] == 1
        assert first["selection"]["segments"]["unmapped"]["unscored"] == 1
        assert late["selection"] is None and late["withheld"] == 4
        assert first["signed_close"] == (20000 if endpoint == "churn" else 30000)
        assert first["stage_weighted"] == 25000
        assert first["last_close"] == (24000 if endpoint == "churn" else 26000)


@pytest.mark.parametrize("week", range(3))
def test_churn_is_the_complement_of_renewal(week: int) -> None:
    from examples.replay_opportunities import synthetic_panel

    day, renewal = synthetic_panel("renewal", week)
    mirror, churn = synthetic_panel("churn", week)
    assert day == mirror
    for left, right in zip(renewal, churn, strict=True):
        assert left.key == right.key and left.event != right.event
        assert left.reference + right.reference == pytest.approx(1)
        if left.candidate is None:
            assert right.candidate is None
        else:
            assert right.candidate is not None
            assert left.candidate + right.candidate == pytest.approx(1)


def test_segments_only_count_actual_selections() -> None:
    from examples.replay_opportunities import synthetic_windows

    for endpoint in ("conversion", "renewal", "churn"):
        for window in synthetic_windows()[endpoint][:2]:
            report = window["selection"]
            for side in ("reference", "candidate"):
                parts = [s["methods"][side] for s in report["segments"].values()]
                selected = [k for part in parts for k in part["keys"]]
                assert sorted(selected) == sorted(report[side]["keys"])
                assert sum(part["hits"] for part in parts) == report[side]["hits"]
                assert sum(n for part in parts for _, n, _ in part["calibration"]) == 4
