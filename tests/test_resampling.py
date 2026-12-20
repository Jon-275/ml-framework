"""Independent arithmetic and refusal checks for the experimental cluster interval."""

import json
from dataclasses import replace
from statistics import fmean
from typing import Any

import numpy as np
import pytest
from ml_framework import resampling as rs
from ml_framework.resampling import ClusterPlan, Member, PairedLoss, cluster_interval
from scripts import check_cluster_interval as check


def panel(n: int = 30) -> tuple[ClusterPlan, tuple[PairedLoss, ...]]:
    roster = tuple(Member(f"row{i}", f"unit{i}") for i in range(n))
    plan = ClusterPlan(roster, "entity", "independent", "points", (33, 5))
    return plan, tuple(PairedLoss(m, i, 0) for i, m in enumerate(roster))


def test_reference_does_not_pool_rows_and_preserves_seed() -> None:
    plan, _ = panel()
    members = plan.roster[:-1] + tuple(Member(f"multi{i}", "unit29") for i in range(100))
    plan = replace(plan, roster=members)
    pairs = tuple(
        PairedLoss(m, 0, 2) if i < 29 else PairedLoss(m, 1, 0) for i, m in enumerate(members)
    )
    result = cluster_interval(plan, pairs)
    assert result == cluster_interval(plan, pairs[::-1])
    assert result.clusters == 30 and result.expected == result.observed == result.matched == 129
    assert result.gain == -57 / 30 and result.blockers == ()
    assert fmean(p.reference - p.candidate for p in pairs) == 42 / 129
    assert result.requested == result.attempted == result.usable == 1999 and result.excluded == 0
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([33, 5])))
    draws = rng.choice([-2] * 29 + [1], size=(1999, 30)).mean(axis=1)
    assert result.lower_95 == sorted(draws)[99]


def test_interpolation_and_ties() -> None:
    plan, rows = panel()
    result = cluster_interval(plan, rows)
    means = np.random.default_rng([33, 5]).choice(30, (1999, 30)).mean(axis=1)
    assert result.gain == 14.5 and result.lower_95 == sorted(means)[99]
    assert rs._lower(np.arange(1999, dtype=float)) == 99
    ties = cluster_interval(plan, tuple(replace(r, reference=0) for r in rows))
    assert ties.lower_95 == ties.gain == 0


@pytest.mark.parametrize("clusters", [1, 29])
def test_insufficient_support(clusters: int) -> None:
    result = cluster_interval(*panel(clusters))
    assert result.blockers == ("insufficient clusters",)
    assert result.attempted == result.usable == result.excluded == 0
    assert result.lower_95 is result.gain is None


def test_refusals_before_sampling(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("unexpected sampling")

    monkeypatch.setattr(rs, "_bootstrap", forbidden)
    plan, rows = panel()
    wrong = Member("PRIVATE_MARKER", "unit2")
    reassigned = replace(rows[2], member=Member("row2", "unit3"))
    for design, data, reason in [
        (replace(plan, cluster_key=None), rows, "missing cluster key"),
        (replace(plan, dependence="unknown"), rows, "unsupported dependence"),
        (replace(plan, dependence="common_shock"), rows, "unsupported dependence"),
        (replace(plan, unit=" "), rows, "missing loss unit"),
        (replace(plan, seed=(-1,)), rows, "invalid seed"),
        (replace(plan, roster=plan.roster * 2), rows, "duplicate roster ID"),
        (plan, rows + (rows[0],), "duplicate pair"),
        (plan, rows[:2] + (reassigned,) + rows[3:], "changed cluster"),
        (plan, rows[1:], "missing pair"),
        (plan, (PairedLoss(wrong, 0, 1),) + rows[1:], "extra pair"),
    ]:
        result = cluster_interval(design, data)
        assert reason in result.blockers and result.lower_95 is None
        assert result.attempted == 0 and "PRIVATE_MARKER" not in repr(result)
    bad = replace(plan, dependence="unknown", cluster_key=" ")
    result = cluster_interval(bad, (PairedLoss(wrong, 0, 1),) + rows[1:])
    assert result.expected == result.observed == 30 and result.matched == 29
    assert set(result.blockers) == {
        "missing cluster key",
        "unsupported dependence",
        "extra pair",
        "missing pair",
    }


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), True, 10**400])
def test_invalid_loss(bad: float) -> None:
    plan, rows = panel()
    result = cluster_interval(plan, (replace(rows[0], candidate=bad),) + rows[1:])
    assert "invalid loss" in result.blockers and result.attempted == 0


def test_arithmetic_failure_and_no_replacement(monkeypatch: pytest.MonkeyPatch) -> None:
    plan, rows = panel()
    extreme = replace(rows[0], reference=1e308, candidate=-1e308)
    assert cluster_interval(plan, (extreme,) + rows[1:]).lower_95 is None
    original = rs._bootstrap

    def damaged(*args: Any, **kwargs: Any) -> np.ndarray:
        draws = original(*args, **kwargs)
        draws[0] = np.nan
        return draws

    monkeypatch.setattr(rs, "_bootstrap", damaged)
    result = cluster_interval(plan, rows)
    assert result.lower_95 is None and result.blockers == ("nonfinite draw",)
    assert (result.attempted, result.usable, result.excluded) == (1999, 1998, 1)


def test_experiment_arithmetic_and_controls() -> None:
    assert all(item["passed"] for item in check.controls())
    assert len(check.controls()) == 5
    for count in (1, 8):
        one = check.audit(np.linspace(-1, 3, 100 * count).reshape(100, count), (48, 51))
        assert one.error <= 1e-12 and not one.blockers
    indices = np.array([[1, 1, 0], [0, 2, 2]])
    np.testing.assert_allclose(check.weighted_draws(np.array([1.0, 3.0, 7.0]), indices), [7 / 3, 5])


def test_case_limits_and_reconciliation() -> None:
    case = check.Summary(
        0, completed=2000, covered=1860, positive=140, attempted=2000 * 1999, usable=2000 * 1999
    )
    assert case.passed
    assert replace(case, covered=1940, positive=60).passed
    assert not replace(case, covered=1941, positive=59).passed
    assert not replace(case, covered=1859, positive=141).passed
    assert not replace(case, error=1.001e-12).passed
    assert not replace(case, completed=1999).passed
    assert not replace(case, usable=1999).passed
    assert not replace(case, refused=1).passed
    assert not check.complete([case] * 4)
    assert not check.complete([case])


def test_incomplete_experiment(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def stop(*args: object, **kwargs: object) -> None:
        raise OSError("PRIVATE_MARKER")

    monkeypatch.setattr(check, "replication", stop)
    assert check.main() == 1
    output = capsys.readouterr()
    assert "PRIVATE_MARKER" not in output.out + output.err
    assert json.loads(output.out.splitlines()[-1])["event"] == "incomplete"
    monkeypatch.setattr(check, "emit", stop)
    assert check.main() == 1
    assert not capsys.readouterr().out


@pytest.mark.parametrize("gains", [np.array([1e18, 1.0, -1e18] * 10), np.arange(100, dtype=float)])
def test_draws_retain_small_terms_and_stream_order(gains: np.ndarray) -> None:
    seed = (3, 5, 71)
    draws = rs._bootstrap(gains, seed, None)
    sampled = np.random.default_rng(seed).choice(gains, size=(1999, len(gains)))
    np.testing.assert_array_equal(draws, [fmean(row) for row in sampled])


def test_missing_identities_and_ambiguous_declarations() -> None:
    plan, rows = panel()
    invalid = Member(" ", "PRIVATE_MARKER")
    result = cluster_interval(
        replace(plan, roster=(invalid,) + plan.roster), rows + (PairedLoss(invalid, 0, 0),)
    )
    assert result.blockers == ("invalid pair identity", "invalid roster identity")
    malformed: dict[str, Any] = {
        "roster": list(plan.roster),
        "dependence": np.array(["independent"]),
    }
    partial = replace(plan, **malformed)
    result = cluster_interval(partial, rows)
    assert result.attempted == 0 and "unsupported dependence" in result.blockers
    assert "mutable roster" in result.blockers


@pytest.mark.parametrize("defect", ["none", "counts", "error", "control", "refusal"])
def test_frozen_experiment_disposition(
    defect: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Fixed results exercise the complete reporting path without performing a trial.
    def fixture(case: int, index: int) -> check.Trial:
        if case == 3 and index == 1999:
            if defect == "refusal":
                return check.Trial(None, 0.0, 0, 0, ("insufficient clusters",))
            if defect == "error":
                return check.Trial(0.0, 2e-12, 1999, 1999, ())
            if defect == "counts":
                return check.Trial(0.0, 0.0, 2000, 1999, ())
        truth = check.CASES[case][0]
        return check.Trial(truth if index < 1900 else truth + 1, 0.0, 1999, 1999, ())

    monkeypatch.setattr(check, "replication", fixture)
    if defect == "control":
        controls = check.controls()
        controls[1]["passed"] = False
        monkeypatch.setattr(check, "controls", lambda: controls)
    assert check.main() == int(defect != "none")
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events[-1] == {"event": "complete", "passed": defect == "none"}
    assert events[2]["covered"] == 1900 and events[2]["positive"] == 100
    assert events[4]["positive"] == 2000
    assert sum(r["event"] == "refusal" for r in events) == int(defect == "refusal")


def test_frozen_seed_and_data_order(monkeypatch: pytest.MonkeyPatch) -> None:
    def capture(values: np.ndarray, seed: tuple[int, ...]) -> check.Trial:
        assert seed == (270901, 3, 4321, 1)
        rng = np.random.default_rng([270901, 3, 4321, 0])
        effects = np.repeat(rng.normal(size=100), 8)
        noise = rng.normal(size=800)
        np.testing.assert_array_equal(values.ravel(), 0.25 + effects + 0.5 * noise)
        return check.Trial(0.0, 0.0, 1999, 1999, ())

    monkeypatch.setattr(check, "audit", capture)
    check.replication(3, 4321)


def test_opposing_paired_losses_retain_small_terms() -> None:
    pairs = tuple(
        PairedLoss(Member(f"{i}.{j}", str(i)), baseline, model)
        for i in range(30)
        for j, (baseline, model) in enumerate(((2**57, 4), (1 + i % 3, 0), (0, 2**57)))
    )
    plan = replace(panel()[0], roster=tuple(p.member for p in pairs))
    result = cluster_interval(plan, pairs)
    assert result.gain == -2 / 3
    assert result.lower_95 is not None and -1 <= result.lower_95 <= result.gain


def test_opposing_clusters_retain_small_terms() -> None:
    # Averaging rounded cluster means alone would turn this loss into a gain.
    rows = tuple(
        PairedLoss(Member(str(i), str(i // 2)), r, c)
        for i, (r, c) in enumerate([(2**57, 0), (0, 4), (2, 0), (0, 0), (0, 2**57), (0, 0)] * 10)
    )
    plan = replace(panel()[0], roster=tuple(row.member for row in rows))
    result = cluster_interval(plan, rows)
    assert result.gain == -1 / 3


def test_draw_cancellation_preserves_sign() -> None:
    from fractions import Fraction

    values = [Fraction(2**57 - 4), Fraction(-(2**57))] + [Fraction(1, 16)] * 28
    seed = (3, 5, 71)
    draws = rs._bootstrap(np.array(values, dtype=float), seed, None, values)
    sample = np.random.default_rng(seed).choice(30, size=(1999, 30))
    balanced = sample[(sample == 0).sum(axis=1) == (sample == 1).sum(axis=1)]
    assert len(balanced) > 0
    for draw, indices in zip(draws, sample, strict=True):
        if (indices == 0).sum() == (indices == 1).sum():
            assert draw == float(sum(values[i] for i in indices) / 30)


@pytest.mark.parametrize(("fault", "category"), [(OSError, "io"), (ArithmeticError, "computation")])
def test_failed_experiment_category(
    fault: type[Exception],
    category: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail(*args: object) -> None:
        raise fault("SECRET")

    monkeypatch.setattr(check, "replication", fail)
    assert check.main() == 1
    out = capsys.readouterr()
    assert "SECRET" not in out.out + out.err
    assert json.loads(out.out.splitlines()[-1]) == dict(
        event="incomplete", case=0, index=0, category=category
    )


def test_conditional_counts_and_targets() -> None:
    """A missing draw, duplicate trial or blanket refusal cannot clear the screen."""
    from scripts import check_conditional_inference as study

    good = check.Trial(0.4, 0.0, 1999, 1999, ())
    denied = check.Trial(None, 0.0, 0, 0, ("unsupported dependence",))
    benefit = [study.Result(i, good) for i in range(128)]
    shock = [study.Result(i, denied, good) for i in range(128)]
    assert study.report("benefit", benefit)["passed"]
    assert not study.report("benefit", shock)["passed"]
    assert not study.report("null", benefit)["passed"]
    assert not study.report("harm", benefit)["passed"]
    assert not study.report("benefit", benefit[:-1])["passed"]
    assert not study.report("benefit", [benefit[0]] * 128)["passed"]
    for invalid in (
        replace(good, usable=1998),
        replace(good, error=1.01e-12),
        replace(good, lower=0.66),
        replace(good, lower=0.0999),
    ):
        rows = [study.Result(i, invalid) for i in range(128)]
        assert not study.report("benefit", rows)["passed"]
    report = study.report("shock", shock)
    assert report["passed"] and report["supported_rate"] is report["coverage"] is None
    assert report["naive_recommended"] == 128
    assert report["not_attempted"] == report["naive_usable"] == 128 * 1999
    assert report["reasons"] == {"unsupported dependence": 128}


def test_common_shock_is_not_independent_replication() -> None:
    """Use a disjoint seed index so this check cannot consume a registered trial."""
    from scripts import check_conditional_inference as study

    shock = study.trial("shock", 500)
    assert shock.actual.blockers == ("unsupported dependence",)
    assert shock.actual.lower is None and shock.actual.attempted == 0
    assert shock.naive and shock.naive.lower is not None and abs(shock.naive.lower) > 0.70
    for case, truth in enumerate((0.0, 0.65, -0.65)):
        rng = np.random.default_rng([270903, case, 500, 0])
        values = truth + rng.normal(size=(40, 1)) + 0.25 * rng.normal(size=(40, 2))
        observed = study.trial(("null", "benefit", "harm")[case], 500)
        assert observed.actual == check.audit(values, (270903, case, 500, 1))


def test_reconcile_every_undefined_auc_draw() -> None:
    """Only paired draws containing both entities have a defined ranking gain."""
    from ml_contracts import canonical_digest
    from ml_delivery.demo import demo_policy
    from ml_framework.promotion_evidence import tabular_gain
    from pydantic import JsonValue

    seed: JsonValue = {"study": "two-entity-auc"}
    words = int(canonical_digest({"bootstrap": seed})[:16], 16)
    index = np.random.default_rng(words).integers(0, 2, size=(1000, 2))
    excluded = int(np.sum(index[:, 0] == index[:, 1]))
    assert 0 < excluded < 1000
    y = np.array([0.0, 1.0])
    usable: list[int] = []
    gain = tabular_gain(demo_policy(min_events=1), y, y, 1 - y, seed, record_usable=usable.append)
    assert gain and gain.gain == gain.lower_bound == 1.0
    assert usable == [1000 - excluded]


def test_conditional_run_keeps_panels_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An otherwise favorable report still fails if a draw was discarded."""
    from scripts import check_conditional_inference as study

    def staged(name: str, index: int) -> study.Result:
        """Exercise output and failure propagation without taking a registered draw."""
        draw = check.Trial(study.TRUTH[name], 0.0, 1999, 1999, ())
        if name == "shock":
            return study.Result(
                index,
                check.Trial(None, 0.0, 0, 0, ("unsupported dependence",)),
                replace(draw, lower=0.75),
            )
        if name == "benefit" and index == 0:
            draw = replace(draw, usable=1998, blockers=("nonfinite draw",))
        return study.Result(index, draw)

    monkeypatch.setattr(study, "trial", staged)
    assert study.main() == 1
    output = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert output[0]["seed"] == 270903 and output[0]["draws"] == 1999
    assert output[-1] == {"event": "complete", "passed": False}
    panels = [r for r in output if r["event"] == "panel"]
    assert [(r["case"], r["index"]) for r in panels] == [
        (case, i) for case in ("null", "benefit", "harm", "shock") for i in range(128)
    ]
    summaries = [r for r in output if r["event"] == "case"]
    assert [r["passed"] for r in summaries] == [True, False, True, True]
    benefit = summaries[1]
    assert benefit["all_rate"][0] == 127 / 128 and benefit["supported_rate"][0] == 1
    assert benefit["excluded"] == 1 and benefit["reasons"] == {"nonfinite draw": 1}
