"""Replay the original top lists with incomplete labels and repeated decisions."""

from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ml_delivery.business_baseline import Outcome, Ranking, Selection, freeze_selection, review
from ml_delivery.capacity import (
    Assignment,
    AuditPlan,
    AuditReport,
    Roster,
    Snapshot,
    WindowAudit,
    audit,
)

START = datetime(2025, 1, 1, tzinfo=UTC)
END = START + timedelta(days=90)
WEEK = timedelta(days=7)
TICK = timedelta(microseconds=1)


def window(
    root: Path, offset: timedelta = timedelta(), capacity: int = 2
) -> tuple[Roster, Snapshot]:
    start, end = START + offset, END + offset
    selection = Selection(
        rule_version="rule-v1",
        candidate_version="model-v1",
        cutoff=start,
        window_end=end,
        capacity=capacity,
        rankings=tuple(
            Ranking(entity=k, available_at=start, reference=r, candidate=c)
            for k, r, c in (("c", 0.1, 0.8), ("b", 0.7, 0.7), ("a", 0.8, 0.7), ("d", 0.2, 0.2))
        ),
    )
    key = freeze_selection(root, selection)
    members = tuple(
        Assignment(
            entity=k,
            unit="private_marker" if k in "ab" else k,
            segment="small" if k in "ab" else "large",
        )
        for k in "abcd"
    )
    labels = tuple(
        Outcome(
            entity=k, cutoff=start, window_end=end, mature_at=end, lost=(k in "ac") != bool(offset)
        )
        for k in "abcd"
    )
    return Roster(selection_digest=key, members=members), Snapshot(
        selection_digest=key, source_digest="f" * 64, source_complete=True, outcomes=labels
    )


def declare(*windows: Roster) -> AuditPlan:
    return AuditPlan(
        windows=windows,
        outcome_definition="loss-v1",
        segments=("small", "large", "absent"),
        minimum_units=2,
    )


@settings(max_examples=12, deadline=None)
@given(
    st.lists(
        st.sampled_from(["reverse", "damage", "interrupt", "missing", "replay", "foreign"]),
        min_size=1,
        max_size=9,
    )
)
def test_end_state(actions: list[str]) -> None:
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        one, x = window(root)
        two, y = window(root, WEEK)
        plan = declare(one, two)
        path = root / "business-baselines" / two.selection_digest
        original = path.read_bytes()

        def run(a: Snapshot, b: Snapshot) -> AuditReport:
            return audit(root, plan, plan.digest(), (a, b), observed_through=END + WEEK)

        baseline = run(x, y)
        assert baseline.units == 3
        assert [
            w.reference.metrics.hits if w.reference.metrics else None for w in baseline.windows
        ] == [1, 1]
        assert [
            w.candidate.metrics.hits if w.candidate.metrics else None for w in baseline.windows
        ] == [2, 0]
        for action in actions:
            if action == "damage":
                path.write_bytes((path.parent / one.selection_digest).read_bytes())
                with pytest.raises(ValueError, match="selection"):
                    run(x, y)
                path.write_bytes(original)
            elif action == "interrupt":
                with patch("os.link", side_effect=OSError), pytest.raises(OSError):
                    window(root, WEEK)
            elif action == "foreign":
                with pytest.raises(ValueError):
                    run(x, y.model_copy(update={"outcomes": x.outcomes}))
            elif action == "missing":
                partial = run(x, y.model_copy(update={"outcomes": ()}))
                assert partial.windows[1].candidate.metrics is None
            elif action == "reverse":
                assert run(y, x.model_copy(update={"outcomes": x.outcomes[::-1]})) == baseline
            else:
                assert run(x, y) == baseline
        assert run(x, y) == baseline and path.read_bytes() == original
        assert len(list(path.parent.iterdir())) == 2


def test_original_capacity_and_known_labels(tmp_path: Path) -> None:
    roster, snapshot = window(tmp_path)
    plan = declare(roster)

    def at(rows: tuple[Outcome, ...], through: datetime, complete: bool = True) -> WindowAudit:
        source = snapshot.model_copy(update={"outcomes": rows, "source_complete": complete})
        return audit(tmp_path, plan, plan.digest(), (source,), observed_through=through).windows[0]

    a, b, c, d = snapshot.outcomes
    c = c.model_copy(update={"mature_at": END + TICK})
    assert at((a, b, c), END - TICK).population.open_window == 4
    now = at((a, b, c), END)
    assert (now.capacity, now.overlap, now.units) == (2, 1, 3)
    assert (
        now.population.hits,
        now.population.negatives,
        now.population.missing,
        now.population.late,
    ) == (1, 1, 1, 1)
    assert now.reference.counts.unknown == 0 and now.candidate.counts.unknown == 1
    assert now.reference.counts.hits == now.candidate.counts.hits == 1
    assert now.candidate.boundary_size == 2 and now.candidate.boundary_selected == 1
    assert now.reference.units == 1 and now.candidate.units == 2
    assert now.reference.metrics is now.candidate.metrics is None
    assert now.blockers == ("unknown_outcomes",)
    assert at((a, b, c), END, False).blockers == ("source_incomplete", "unknown_outcomes")
    assert now.segments[1].blockers == ("unknown_outcomes",)
    assert now.segments[1].counts.late == now.segments[1].counts.missing == 1
    assert [(s.reference_slots, s.candidate_slots) for s in now.segments] == [
        (2, 1),
        (0, 1),
        (0, 0),
    ]
    assert at((c.model_copy(update={"lost": False}), b, a), END) == now
    assert at((a, b, c), END + TICK).candidate.metrics is None
    unchecked = at((a, b, c, d), END + TICK, False)
    assert unchecked.reference.metrics is unchecked.candidate.metrics is None
    assert unchecked.blockers == ("source_incomplete",)
    assert all("source_incomplete" in s.blockers for s in unchecked.segments)
    result = at((d, b, c, a), END + TICK)
    old = review(tmp_path, roster.selection_digest, (a, b, c, d), observed_through=END + TICK)
    assert result.reference.metrics == old.reference and old.reference.precision == 0.5
    assert result.candidate.metrics == old.candidate and old.candidate.loss_share_found == 1
    small, large, absent = result.segments
    assert small.units == 1 and small.blockers == ("few_units",)
    assert large.units == 2 and not large.blockers
    assert absent.units == 0 and absent.blockers == ("absent",)
    assert "private_marker" not in repr(plan) + result.model_dump_json()
    assert at((a, b, c), END) == now


def test_full_capacity_no_losses(tmp_path: Path) -> None:
    roster, source = window(tmp_path, capacity=4)
    plan = declare(roster)
    rows = tuple(
        r.model_copy(update={"lost": False, "cutoff": START.astimezone(timezone(WEEK / 168))})
        for r in source.outcomes
    )
    snapshot = source.model_copy(update={"outcomes": rows})
    report = audit(tmp_path, plan, plan.digest(), (snapshot,), observed_through=END)
    result = report.windows[0]
    assert result.overlap == 4 and result.reference.metrics == result.candidate.metrics
    assert result.candidate.metrics and result.candidate.metrics.loss_share_found is None
    assert result.candidate.metrics.precision == 0
    assert not report.authorized


@pytest.mark.parametrize(
    "issue",
    [
        "duplicate",
        "early",
        "foreign",
        "wrong_end",
        "missing",
        "extra",
        "copy",
        "future",
        "mapping",
        "plan",
        "digest",
        "order",
        "reassign",
        "unsafe",
        "segment",
    ],
)
def test_refuse_invalid_bindings(tmp_path: Path, issue: str) -> None:
    roster, source = window(tmp_path)
    first, *rest = source.outcomes
    later, other = window(tmp_path, WEEK)
    if issue == "duplicate":
        rest.append(first)
    if issue == "early":
        first = first.model_copy(update={"mature_at": END - TICK})
    if issue == "foreign":
        first = first.model_copy(update={"entity": "private_marker"})
    if issue == "wrong_end":
        first = first.model_copy(update={"window_end": END - TICK})
    if issue == "copy":
        first = first.model_copy(update={"lost": 1})
    source = source.model_copy(update={"outcomes": (first, *rest)})
    if issue == "mapping":
        roster = roster.model_copy(update={"members": roster.members[1:]})
    if issue == "unsafe":
        roster = roster.model_copy(update={"selection_digest": "../private_marker"})
    if issue in {"reassign", "segment"}:
        changed = later.members[0].model_copy(
            update={"unit": "other"} if issue == "reassign" else {"segment": "private_marker"}
        )
        later = later.model_copy(update={"members": (changed, *later.members[1:])})
    sources: tuple[Snapshot, ...] = (source, other)
    if issue == "missing":
        sources = (source,)
    if issue == "extra":
        sources = (*sources, source)
    with pytest.raises(ValueError) as exc:
        plan = declare(later, roster) if issue == "order" else declare(roster, later)
        expected = plan.digest()
        if issue == "plan":
            plan = plan.model_copy(update={"minimum_units": 1})
        if issue == "digest":
            expected = "a" * 64
        audit(
            tmp_path,
            plan,
            expected,
            sources,
            observed_through=START if issue == "future" else END + WEEK,
        )
    assert "private_marker" not in str(exc.value)


@pytest.mark.parametrize(
    "change", ["version", "horizon", "same_cutoff", "missing_file", "bad_json", "duplicate_member"]
)
def test_reject_incompatible_history(tmp_path: Path, change: str) -> None:
    first, before = window(tmp_path)
    second, after = window(tmp_path, WEEK)
    path = tmp_path / "business-baselines" / second.selection_digest
    selection = Selection.model_validate_json(path.read_bytes())
    if change == "missing_file":
        path.unlink()
    elif change == "bad_json":
        path.write_text('{"a":"private_marker","a":2}')
    elif change == "duplicate_member":
        second = second.model_copy(update={"members": (*second.members, second.members[0])})
    else:
        update: dict[str, object] = {"candidate_version": "changed"}
        if change == "horizon":
            update = {"window_end": END + WEEK + TICK}
        elif change == "same_cutoff":
            update = {
                "cutoff": START,
                "window_end": END,
                "rankings": tuple(
                    r.model_copy(update={"available_at": START}) for r in selection.rankings[::-1]
                ),
            }
        modified = selection.model_copy(update=update)
        key = freeze_selection(tmp_path, modified)
        second = second.model_copy(update={"selection_digest": key})
        after = after.model_copy(update={"selection_digest": key, "outcomes": ()})
    plan = declare(first, second)
    with pytest.raises(ValueError) as exc:
        audit(tmp_path, plan, plan.digest(), (before, after), observed_through=END + 2 * WEEK)
    assert "private_marker" not in str(exc.value)
    assert str(tmp_path) not in str(exc.value)


def test_outcome_and_source_bindings(tmp_path: Path) -> None:
    roster, snapshot = window(tmp_path)
    plan = declare(roster)

    def run(source: Snapshot) -> WindowAudit:
        return audit(tmp_path, plan, plan.digest(), (source,), observed_through=END).windows[0]

    initial = run(snapshot)
    changed = run(snapshot.model_copy(update={"source_digest": "e" * 64}))
    assert initial != changed and initial.outcome_digest == changed.outcome_digest
    first, *others = snapshot.outcomes
    revised = first.model_copy(update={"lost": False})
    corrected = run(snapshot.model_copy(update={"outcomes": (revised, *others)}))
    assert initial.outcome_digest != corrected.outcome_digest
    assert corrected.reference.counts.hits == 0 and initial.reference.counts.hits == 1
    assert run(snapshot) == initial
