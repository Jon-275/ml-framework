"""Reconcile exact denominators for seller and territory views."""

from fractions import Fraction

import pytest
from examples.allocation.balance import summarize
from examples.allocation.layout import candidates
from examples.allocation.units import build_units
from tests.test_layout_allocation import pools
from tests.test_units_allocation import snapshot


def test_dominant() -> None:
    part = snapshot("S09")
    scored = []
    for x in candidates(part, build_units(part), pools("S09"), counts=(2,)):
        if x.gaps:
            continue
        rows = tuple((k, t, dict(x.staff)[t]) for k, t in x.accounts.items())
        report = summarize(part, rows, tuple((t, s, 120) for t, s in x.staff))
        for view in (report.sellers, report.territories):
            assert sum(r.count for r in view.rows) == 3
            assert sum(r.installed for r in view.rows) == 6
            assert sum(r.minutes or 0 for r in view.rows) == 180
            assert view.lower_bound == Fraction(3, 10)
            assert view.worst_deviation is not None
            scored.append(view.worst_deviation)
    assert min(scored) == Fraction(3, 10)


def test_missing_and_queue() -> None:
    part = snapshot("S01")
    rows = (("A", "T0", "X"), ("B", "T1", "Y"), ("C", None, None))
    report = summarize(part, rows, (("T0", "X", 60), ("T1", "Y", 60)))
    assert report.unresolved == ("C",) and report.missing == 1
    assert report.sellers.lower_bound is None
    assert report.sellers.rows[0].concentration == 1
    assert report.territories.rows[0].travel is None
    with pytest.raises(ValueError):
        summarize(part, rows[:2], (("T0", "X", 60), ("T1", "Y", 60)))


def test_shared_capacity() -> None:
    part = snapshot("S02")
    rows = (("A", "T0", "X"), ("B", "T1", "X"), ("C", "T1", "Y"), ("D", "T1", "Y"))
    allocations = (("T0", "X", 60), ("T1", "X", 120), ("T1", "Y", 180))
    report = summarize(part, rows, allocations)
    assert sum(r.capacity or 0 for r in report.territories.rows) == 360
    assert report.territories.rows[1].utilization == Fraction(3, 5)
    for bad in ((*allocations, allocations[0]), (("T0", "X", 180), *allocations[1:])):
        with pytest.raises(ValueError):
            summarize(part, rows, bad)


def test_matrix_never_imputes_a_missing_leg() -> None:
    from examples.allocation.balance import Travel
    from tests.test_inputs_allocation import TICK
    from tests.test_scope_allocation import END, NOW

    part = snapshot("S01")
    matrix = Travel(
        source="synthetic",
        revision="1",
        available=NOW,
        start=NOW,
        end=END,
        entries=(("A", "X", 8),),
    )
    rows = (("A", "T0", "X"), ("B", "T1", "Y"), ("C", None, None))
    allocation = (("T0", "X", 60), ("T1", "Y", 60))
    report = summarize(part, rows, allocation, travel=matrix)
    assert tuple(r.travel for r in report.sellers.rows) == (8, None)
    with pytest.raises(ValueError):
        summarize(
            part, rows, allocation, travel=matrix.model_copy(update={"available": NOW + TICK})
        )
