"""Exercise evidence readback on disposable sealed and development panels."""

from datetime import timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ml_contracts.evidence_descriptor import EvidenceDescriptor
from ml_delivery.assessment import evaluate, freeze
from ml_delivery.brief import audit_brief, portfolio
from ml_delivery.cli import main
from ml_delivery.demand_pilot import run_pilot
from ml_framework.assessment import Plan, compare, example
from ml_framework.evidence import describe_assessment, describe_panel

DEMO = "eca989ae037fd44be17a0d73303b9ceb09d41d6003d2e1fe3ddbd644ec35e482"


def later(plan: Plan) -> Plan:
    """Create a disjoint historical panel with unchanged lead times."""
    shifted = tuple(
        m.model_copy(
            update={
                name: getattr(m, name) + timedelta(days=30)
                for name in ("cutoff", "available", "outcome_at", "mature_at")
            }
        )
        for m in plan.population
    )
    return plan.model_copy(
        update={"population": shifted, "evaluation_time": plan.evaluation_time + timedelta(days=30)}
    )


@settings(max_examples=6, deadline=None)
@given(st.lists(st.sampled_from(["prior", "absent", "empty", "self"]), max_size=6))
def test_readback_never_changes_claims(sequence: list[str]) -> None:
    plan, rows = example()
    with TemporaryDirectory() as folder:
        root = Path(folder)
        first = evaluate(root, freeze(root, plan), rows).digest()
        last = evaluate(root, freeze(root, later(plan)), rows).digest()
        assert first == DEMO

        def stored() -> dict[Path, bytes]:
            return {
                p: p.read_bytes()
                for p in root.rglob("*")
                if p.is_file() and p.suffix not in (".sqlite-shm", ".sqlite-wal")
            }

        before = stored()
        expected = audit_brief(root, last, first)
        assert "Separate historical panels" in expected
        assert "Previous review" not in audit_brief(root, first, last)
        assert expected.count("12 of 12") == 2 and expected.count("1 to 12 days") == 2
        assert (
            expected.count("0 excluded draws") == 2 and expected.count(plan.reference_digest) == 2
        )
        for action in sequence:
            if action == "prior":
                assert audit_brief(root, last, first) == expected
            else:
                with pytest.raises((ValueError, FileNotFoundError)):
                    audit_brief(root, last, {"empty": "", "self": last, "absent": "0" * 64}[action])
        assert audit_brief(root, last, first) == expected and stored() == before


@pytest.mark.parametrize(
    "field", ["interior", "reference_digest", "split", "draws", "min_rows", "reassign"]
)
def test_prior_definitions_must_match(tmp_path: Path, field: str) -> None:
    plan, rows = example()
    changed = later(plan)
    members = list(changed.population)
    if field in ("interior", "reassign"):
        if field == "interior":
            members[4] = members[4].model_copy(
                update={"outcome_at": members[4].outcome_at + timedelta(microseconds=1)}
            )
        else:
            members[4] = members[4].model_copy(update={"entity": members[3].entity})
        changed = changed.model_copy(update={"population": tuple(members)})
    else:
        changed = changed.model_copy(
            update={
                field: {
                    "reference_digest": "d" * 64,
                    "split": "temporal",
                    "draws": 800,
                    "min_rows": 4,
                }[field]
            }
        )
    first = evaluate(tmp_path, freeze(tmp_path, plan), rows)
    last = evaluate(tmp_path, freeze(tmp_path, changed), rows)
    with pytest.raises(ValueError, match="incompatible"):
        audit_brief(tmp_path, last.digest(), first.digest())


def test_exact_pairing_and_revalidation() -> None:
    plan, rows = example()
    item = compare(plan, rows)
    before = item.model_dump_json()
    evidence = describe_panel(plan, rows[::-1], DEMO)
    assert evidence == EvidenceDescriptor.model_validate_json(evidence.model_dump_json())
    assert evidence.weight == "entity" and evidence.sampling == "entity"
    assert (
        evidence.score_unit == "squared probability"
        and evidence.direction == "reference minus candidate"
    )
    assert evidence.attempted == evidence.usable == 1000 and evidence.excluded_draws == 0
    for field in ("candidate", "actual", "reference"):
        replacement = 1 - rows[0].actual if field == "actual" else 0.2
        revised = (rows[0].model_copy(update={field: replacement}), *rows[1:])
        other = plan.model_copy(update={"model_digest": "b" * 64})
        alt = describe_panel(other, revised, compare(other, revised).digest())
        if field == "candidate":
            evidence.require_match(alt)
        else:
            with pytest.raises(ValueError):
                evidence.require_match(alt)
    with pytest.raises(ValueError):
        evidence.require_match(describe_assessment(plan, item))
    for field, value in (
        ("units", 3),
        ("rows", 2),
        ("groups", ()),
        ("unit", "kg"),
        ("plan_digest", "a" * 64),
    ):
        with pytest.raises(ValueError):
            describe_assessment(plan, item.model_copy(update={field: value}))
    for field, value in (
        ("usable", 1001),
        ("schema_version", "9.9.9"),
        ("units", 13),
        ("sampling", "row"),
    ):
        with pytest.raises(ValueError):
            evidence.require_match(evidence.model_copy(update={field: value}))
    changed = tuple(
        m.model_copy(update={"cutoff": m.cutoff.astimezone(timezone(timedelta(hours=-5)))})
        for m in plan.population
    )
    offset = plan.model_copy(update={"population": changed})
    evidence.require_match(describe_panel(offset, rows, compare(offset, rows).digest()))
    assert item.model_dump_json() == before and item.digest() == DEMO


def test_report_redacts_missing_groups_and_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan, rows = example()
    private = tmp_path / "private-marker"
    plan = plan.model_copy(update={"required_groups": ("all", "private-marker")})
    digest = evaluate(private, freeze(private, plan), rows).digest()
    text = audit_brief(private, digest)
    assert "private-marker" not in text and "0 entities" in text and "below minimum" in text
    assert "squared probability" in text and "lower order statistic" in text
    for prior in ("private-marker", "0" * 64, ""):
        assert (
            main(
                [
                    "--workspace",
                    str(private),
                    "--verbose",
                    "report",
                    "--candidate",
                    digest,
                    "--previous",
                    prior,
                ]
            )
            == 2
        )
        out = capsys.readouterr()
        assert not out.out and "private-marker" not in out.err and len(out.err.splitlines()) == 1


def test_meter_summary() -> None:
    pilot = run_pilot()
    text = portfolio([pilot])
    assert "1 to 24 hours" in text and "Reference is the same hour yesterday" in text
    assert pilot.reference_digest in text and f"Reserved {pilot.audit_rows_reserved}" in text


def test_changed_maturity_and_missing_seal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan, rows = example()
    first = describe_panel(plan, rows, DEMO)
    changed = plan.population[0].model_copy(update={"mature_at": plan.population[0].outcome_at})
    revised = plan.model_copy(update={"population": (changed, *plan.population[1:])})
    with pytest.raises(ValueError):
        first.require_match(describe_panel(revised, rows, compare(revised, rows).digest()))
    evaluate(tmp_path, freeze(tmp_path, plan), rows)
    db = tmp_path / "assessments" / "audit.sqlite"
    db.rename(tmp_path / "backup")
    assert main(["--workspace", str(tmp_path), "--verbose", "report", "--candidate", DEMO]) == 2
    out = capsys.readouterr()
    assert not out.out and str(tmp_path) not in out.err and not db.exists()


def test_extreme_legacy_draws_are_not_marked_finite() -> None:
    plan, rows = example()
    plan = plan.model_copy(update={"metric": "mae", "unit": "points"})
    panel = tuple(
        row.model_copy(
            update={"actual": 0.0, "candidate": 0.0, "reference": 1e308 if i % 6 == 0 else 0.0}
        )
        for i, row in enumerate(rows)
    )
    import numpy as np

    with np.errstate(over="ignore"):
        # One extreme singleton has a finite point and bound, but repeated draws overflow.
        plan = plan.model_copy(update={"population": plan.population[:6]})
        result = compare(plan, panel[:6])
    assert describe_assessment(plan, result).usable is None


def test_matching_training_window() -> None:
    plan, rows = example()
    detail = describe_panel(plan, rows, compare(plan, rows).digest())
    for change in (
        {"training_end": plan.training_end - timedelta(days=1)},
        {"train_entities": ("changed",)},
        {"evaluation_time": plan.evaluation_time + timedelta(days=1)},
    ):
        revised = plan.model_copy(update=change)
        with pytest.raises(ValueError):
            detail.require_match(describe_panel(revised, rows, compare(revised, rows).digest()))
