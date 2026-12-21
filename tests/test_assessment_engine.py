"""Compatibility, observation identity and transaction boundaries for matched comparisons."""

import json
from contextlib import closing
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ml_contracts import canonical_digest
from ml_contracts.sqlite import connect_sqlite
from ml_delivery import assessment as audit

DEMO = "eca989ae037fd44be17a0d73303b9ceb09d41d6003d2e1fe3ddbd644ec35e482"


def test_engine_handles_existing_delivery_inputs() -> None:
    from ml_framework import assessment as engine

    for name in ("Member", "Plan", "Prediction", "Assessment", "compare", "example"):
        assert getattr(audit, name) is getattr(engine, name)
    plan, rows = audit.example()
    assert engine.compare(plan, rows[::-1]).digest() == DEMO
    # Digest of the sorted, persisted observation claims in a v0.1.1 workspace.
    assert canonical_digest([*sorted(audit._members(plan))]) == (
        "efba06e83bd3a3a7365db2eee948006ea74b45f39afc784e0bb69002a5187447"
    )
    wrong = rows[0].model_copy(update={"actual": float("nan")})
    for panel in (rows[:-1], (*rows, rows[0]), (wrong, *rows[1:])):
        with pytest.raises(ValueError):
            engine.compare(plan, panel)


def test_original_draw_sequence_and_loss_arithmetic() -> None:
    plan, rows = audit.example()
    m = plan.population[0]
    members = tuple(
        m.model_copy(
            update={
                "entity": f"u{i % 137}",
                "key": f"k{i}",
                "outcome_at": m.outcome_at + timedelta(seconds=i),
            }
        )
        for i in range(311)
    )
    panel = tuple(
        rows[i % 12].model_copy(update={"key": f"k{i}", "candidate": (i % 19) / 18})
        for i in range(311)
    )
    result = audit.compare(plan.model_copy(update={"population": members, "draws": 501}), panel)
    # Captured independently from v0.1.1 before the move. 137 uneven histories span two batches.
    assert result.digest() == "a495e25293d7005f9ea86d1223ca109cea76b29064ac2938476f2bc598c0bdfc"


def test_equal_entity_weight_can_reverse_the_sign() -> None:
    import numpy as np
    from ml_contracts import PromotionPolicy
    from ml_framework.promotion_evidence import tabular_gain

    plan, _ = audit.example()
    m = plan.population[0]
    members = tuple(
        m.model_copy(
            update={
                "entity": f"u{min(i, 10)}",
                "key": f"k{i}",
                "outcome_at": m.outcome_at + timedelta(seconds=i),
            }
        )
        for i in range(110)
    )
    panel = tuple(
        audit.Prediction(
            key=m.key, actual=0.0, candidate=2.0 if i < 10 else 0.0, reference=float(i >= 10)
        )
        for i, m in enumerate(members)
    )
    result = audit.compare(
        plan.model_copy(
            update={
                "population": members,
                "metric": "mae",
                "unit": "usd",
                "required_groups": ("all", "absent"),
            }
        ),
        panel,
    )
    assert result.units == 11 and result.rows == 110
    assert result.gain == pytest.approx(-19 / 11, abs=1e-12) and result.lower_95 == -2
    policy = PromotionPolicy(
        schema_version="0.2.0",
        policy_id="observations",
        model_id="example",
        task="regression",
        metric="mae",
        direction="minimize",
    )
    usable: list[int] = []
    estimate = tabular_gain(
        policy,
        np.array([row.actual for row in panel]),
        np.array([row.candidate for row in panel]),
        np.array([row.reference for row in panel]),
        {"study": "unequal-history"},
        entities=[member.entity for member in members],
        record_usable=usable.append,
    )
    assert estimate is not None
    assert estimate.units == 11 and usable == [estimate.resamples]
    assert estimate.gain == pytest.approx(80 / 110, abs=1e-12)
    assert ("absent", 0) in result.groups
    assert result.blockers == ("insufficient group absent", "gain not established")


def test_alias_rejected_even_under_other_offset_and_group(tmp_path: Path) -> None:
    plan, rows = audit.example()
    a, b, *rest = plan.population
    duplicate = a.model_copy(
        update={
            "key": b.key,
            "group": "other",
            "cutoff": a.cutoff.astimezone(timezone(timedelta(hours=-5))),
        }
    )
    invalid = plan.model_copy(update={"population": (a, duplicate, *rest)})
    with pytest.raises(ValueError, match="duplicate entity"):
        audit.compare(invalid, rows)
    with pytest.raises(ValueError, match="duplicate entity"):
        audit.freeze(tmp_path, invalid)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "field", ["training_end", "evaluation_time", "cutoff", "available", "outcome_at", "mature_at"]
)
def test_no_truncation_at_boundary(field: str) -> None:
    plan, _ = audit.example()
    data = json.loads(plan.model_dump_json())
    obj = data if field in data else data["population"][0]
    obj[field] = obj[field].replace("Z", ".0000001Z")
    with pytest.raises(ValueError):
        audit.Plan.model_validate_json(json.dumps(data))


def test_nanosecond_objects_are_rejected() -> None:
    m = audit.example()[0].population[0]
    with pytest.raises(ValueError):
        audit.Member.model_validate(
            m.model_copy(update={"available": pd.Timestamp(m.cutoff) + pd.Timedelta(1, "ns")})
        )


def test_dst_and_freeze_retry(tmp_path: Path) -> None:
    plan, rows = audit.example()
    early = datetime(2025, 11, 2, 1, 30, tzinfo=ZoneInfo("America/New_York"))
    late = early.replace(fold=1)
    m = plan.population[0].model_copy(
        update={
            "available": early,
            "cutoff": late,
            "outcome_at": late + timedelta(days=1),
            "mature_at": late + timedelta(days=2),
        }
    )
    valid = plan.model_copy(
        update={
            "population": (m, *plan.population[1:]),
            "evaluation_time": datetime(2026, 1, 1, tzinfo=UTC),
        }
    )
    key = audit.freeze(tmp_path, valid)
    assert audit.freeze(tmp_path, valid) == key
    assert audit.evaluate(tmp_path, key, rows) == audit.compare(valid, rows)
    bad = m.model_copy(update={"available": late, "cutoff": early})
    with pytest.raises(ValueError, match="future data"):
        audit.Plan.model_validate(
            valid.model_copy(update={"population": (bad, *plan.population[1:])})
        )


@settings(max_examples=5, deadline=None)
@given(st.lists(st.booleans(), min_size=1, max_size=4))
def test_uncommitted_failures_and_legacy_index_upgrade(sequence: list[bool]) -> None:
    with TemporaryDirectory() as folder:
        root = Path(folder)
        plan, rows = audit.example()
        key = audit.freeze(root, plan)
        path = root / "assessments" / "audit.sqlite"
        with closing(connect_sqlite(path)) as db, db:
            db.execute(
                "CREATE TABLE claims(member TEXT PRIMARY KEY, plan TEXT NOT NULL, result TEXT)"
            )
            db.execute("INSERT INTO claims VALUES ('old','previous','untouched')")
        for duplicate in sequence:
            invalid = (*rows, rows[0]) if duplicate else rows[:-1]
            with pytest.raises(ValueError, match="entire frozen"):
                audit.evaluate(root, key, invalid)
            with closing(connect_sqlite(path, read_only=True)) as db:
                assert db.execute("SELECT * FROM claims").fetchall() == [
                    ("old", "previous", "untouched")
                ]
        result = audit.evaluate(root, key, rows)
        assert audit.inspect_result(root, DEMO) == result
        with closing(connect_sqlite(path, read_only=True)) as db:
            assert db.execute("SELECT count(*) FROM claims WHERE result=?", (DEMO,)).fetchone() == (
                12,
            )
            assert db.execute("SELECT result FROM claims WHERE member='old'").fetchone() == (
                "untouched",
            )
            assert db.execute("PRAGMA index_info(claims_by_plan)").fetchall() == [(0, 1, "plan")]


def test_compare_does_not_load_dataframe_or_delivery_stack() -> None:
    import subprocess
    import sys

    probe = """
import sys
import ml_framework as api
from ml_framework.assessment import example, compare
assert compare(*example()).units == 6
assert not {'pandas', 'sklearn', 'ml_delivery', 'ml_adapters', 'ml_http'} & sys.modules.keys()
assert set(api.__all__) <= set(dir(api))
from ml_framework import data, model
assert "Model" in api.__all__
for name in api.__all__:
    owner = model if name == "Model" else data
    assert getattr(api,name) is getattr(owner,name)
"""
    subprocess.run([sys.executable, "-I", "-c", probe], check=True)


def test_delivery_requires_framework_with_comparison_engine() -> None:
    import importlib.metadata as md

    from packaging.requirements import Requirement

    deps = [Requirement(line) for line in md.requires("ml-delivery") or []]
    bounds = [d.specifier for d in deps if d.name == "ml-framework"]
    assert bounds and all(not s.contains("0.1.1") for s in bounds)
    assert all(s.contains(md.version("ml-framework"), prereleases=True) for s in bounds)


def test_offset_round_trip_cannot_reopen_a_sealed_panel(tmp_path: Path) -> None:
    plan, rows = audit.example()
    original = audit.freeze(tmp_path, plan)
    audit.evaluate(tmp_path, original, rows)
    for seconds in (30, -10, 0.5, 19800):
        zone = timezone(timedelta(seconds=seconds))
        shifted = plan.model_copy(
            update={
                "population": tuple(
                    m.model_copy(update={"outcome_at": m.outcome_at.astimezone(zone)})
                    for m in plan.population
                )
            }
        )
        if seconds == 19800:
            assert audit.freeze(tmp_path, shifted) == original
            with pytest.raises(ValueError, match="consumed"):
                audit.evaluate(tmp_path, original, rows)
        else:
            with pytest.raises(ValueError, match="whole minutes"):
                audit.freeze(tmp_path, shifted)
    with closing(connect_sqlite(tmp_path / "assessments" / "audit.sqlite", read_only=True)) as db:
        assert db.execute("SELECT count(*) FROM claims").fetchone() == (12,)


def test_retry_mismatch_keeps_private_path_out_of_verbose_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from ml_delivery.cli import main

    plan, _ = audit.example()
    digest = audit.freeze(tmp_path, plan)
    source = tmp_path / "plan.json"
    source.write_text(plan.model_dump_json())
    (tmp_path / "assessments" / "plans" / digest).write_text(
        plan.model_copy(update={"seed": 19}).model_dump_json()
    )
    args = ["--workspace", str(tmp_path), "--verbose", "freeze-plan", "--input", str(source)]
    assert main(args) == 2
    output = capsys.readouterr()
    assert not output.out and str(tmp_path) not in output.err and digest not in output.err


@settings(deadline=None, max_examples=30)
@given(st.lists(st.floats(min_value=0, max_value=1), min_size=12, max_size=12))
def test_prediction_identity_matches_contract_digest(values: list[float]) -> None:
    plan, rows = audit.example()
    panel = tuple(
        row.model_copy(update={"candidate": value, "reference": -0.0})
        for row, value in zip(rows, values, strict=True)
    )
    expected = canonical_digest({row.key: row.digest() for row in panel})
    assert audit.compare(plan, panel[::-1]).panel_digest == expected


def test_prevalidated_predictions_need_no_json_reparse(monkeypatch: pytest.MonkeyPatch) -> None:
    plan, rows = audit.example()

    def unexpected(*args: object, **kwargs: object) -> None:
        raise AssertionError("redundant JSON round trip per prediction")

    monkeypatch.setattr(audit.Prediction, "model_validate_json", unexpected)
    assert audit.compare(plan, rows).digest() == DEMO
    bad = rows[0].model_copy(update={"candidate": float("nan")})
    with pytest.raises(ValueError):
        audit.compare(plan, (bad, *rows[1:]))


def test_inspect_replays_complete_calculation_without_claiming_rows(tmp_path: Path) -> None:
    from ml_framework.assessment import inspect_report
    from pydantic import ValidationError

    plan, rows = audit.example()
    original = audit.compare(plan, rows)
    assert inspect_report(plan, rows[::-1], DEMO) == original
    changed = rows[0].model_copy(update={"key": rows[1].key})
    with pytest.raises(ValueError, match="exactly once"):
        inspect_report(plan, (changed, *rows[1:]), DEMO)
    for field, value in (("gain", 1.0), ("blockers", ("unverified",)), ("lower_95", -1.0)):
        forged = original.model_copy(update={field: value})
        with pytest.raises(ValueError, match="digest mismatch"):
            inspect_report(plan, rows, forged.digest())
    with pytest.raises(ValueError, match="digest mismatch"):
        inspect_report(plan.model_copy(update={"min_units": 10}), rows, DEMO)
    changed = rows[0].model_copy(update={"reference": 0.1234})
    with pytest.raises(ValueError, match="digest mismatch"):
        inspect_report(plan, (changed, *rows[1:]), DEMO)
    with pytest.raises(ValidationError):
        inspect_report(plan, rows, "")
    key = audit.freeze(tmp_path, plan)
    assert audit.evaluate(tmp_path, key, rows) == original
    db_path = tmp_path / "assessments" / "audit.sqlite"
    with closing(connect_sqlite(db_path)) as db, db:
        db.execute("DELETE FROM claims WHERE member=(SELECT min(member) FROM claims)")
    assert inspect_report(plan, rows, DEMO) == original
    with pytest.raises(ValueError, match="no matching audit seal"):
        audit.inspect_result(tmp_path, DEMO)


def test_ml_dependencies_include_current_build_and_exclude_other_minor_lines() -> None:
    from importlib import metadata

    from packaging.requirements import Requirement
    from packaging.version import Version

    for name in ("ml-delivery", "ml-framework", "ml-adapters", "ml-contracts", "ml-http"):
        version = Version(metadata.version(name))
        for line in metadata.requires(name) or ():
            dep = Requirement(line)
            if dep.name.startswith("ml-"):
                assert dep.specifier.contains(version, prereleases=True)
                assert not dep.specifier.contains("0.1.2.dev0", prereleases=True)
                assert not dep.specifier.contains("0.3.0")


def test_frozen_replay_preserves_primary_weight_and_order() -> None:
    """Keep both signs, both bounds and every blocker when prediction order reverses."""
    from ml_framework.evidence import frozen_panel
    from scripts import check_repeated_measures as study

    plan, rows = study.fixture()
    ordered = frozen_panel(
        plan,
        rows[::-1],
        expected_plan=study.PLAN,
        expected_panel=study.PANEL,
        primary_endpoints=(("mae", "entity"),),
    )
    assert ordered == rows
    entity = audit.compare(plan, ordered)
    row = study.promotion(plan, ordered)
    assert (entity.rows, entity.units, row.units) == (110, 11, 11)
    assert entity.gain == pytest.approx(-19 / 11, abs=1e-12)
    assert row.gain == pytest.approx(80 / 110, abs=1e-12)
    assert study.compare(plan, rows[::-1]) == study.compare(plan, rows)


def test_reject_changed_or_additional_primary_before_scoring() -> None:
    """The descriptive row estimate cannot replace or join the entity endpoint."""
    from unittest.mock import patch

    from ml_framework import assessment
    from scripts import check_repeated_measures as study

    plan, rows = study.fixture()
    primary = ("mae", "entity")
    extra = ("mae", "row")
    for endpoints in ((), (extra,), (("brier", "entity"),), (primary, extra), (primary, primary)):
        with (
            patch.object(assessment, "compare") as score,
            pytest.raises(study.Discrepancy, match="primary"),
        ):
            study.compare(plan, rows, primary_endpoints=endpoints)
        score.assert_not_called()


def test_panel_pins_cover_clock_vintage_membership_and_losses() -> None:
    """A revised but individually valid replay still differs from the frozen one."""
    from ml_framework.evidence import frozen_panel
    from scripts import check_repeated_measures as study

    plan, rows = study.fixture()
    first, *rest = plan.population
    tick = timedelta(microseconds=1)

    def check(proposed: audit.Plan, submitted: tuple[audit.Prediction, ...]) -> None:
        """Use the original pins even when both inputs change."""
        frozen_panel(
            proposed,
            submitted,
            expected_plan=study.PLAN,
            expected_panel=study.PANEL,
            primary_endpoints=(("mae", "entity"),),
        )

    for changes in (
        {"unit": "cents"},
        {"snapshot_digest": "d" * 64},
        {"model_digest": "d" * 64},
        {"reference_digest": "d" * 64},
        {"training_end": plan.training_end - tick},
        {"evaluation_time": plan.evaluation_time + tick},
        {"train_entities": ("different",)},
        {"population": (first.model_copy(update={"cutoff": first.cutoff + tick}), *rest)},
        {"population": (first.model_copy(update={"available": first.available - tick}), *rest)},
        {"population": (first.model_copy(update={"outcome_at": first.outcome_at + tick}), *rest)},
        {"population": (first.model_copy(update={"mature_at": first.mature_at + tick}), *rest)},
        {"population": (first.model_copy(update={"entity": "other"}), *rest)},
    ):
        with pytest.raises(ValueError, match="plan"):
            check(plan.model_copy(update=changes), rows)
    shortened = plan.model_copy(update={"population": tuple(rest)})
    with pytest.raises(ValueError, match="plan"):
        check(shortened, rows[1:])
    late = first.model_copy(update={"available": first.cutoff + tick})
    with pytest.raises(ValueError, match="future"):
        check(plan.model_copy(update={"population": (late, *rest)}), rows)
    for field in ("actual", "reference", "candidate"):
        with pytest.raises(ValueError, match="panel"):
            check(plan, (rows[0].model_copy(update={field: 7.0}), *rows[1:]))
    for submitted in (rows[1:], (*rows, rows[0]), (rows[1], *rows[1:])):
        with pytest.raises(ValueError, match="exactly once"):
            check(plan, submitted)
