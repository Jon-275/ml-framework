"""Check the paired sign examples by enumerating every equally likely null outcome."""

from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest

GUIDE = Path(__file__).resolve().parents[1] / "docs/roadmap/inference.md"


@pytest.mark.parametrize(
    ("case", "candidate", "endpoints"),
    [
        ("Wins", (0,) * 7 + (11,), 1),
        ("One tie", (0,) * 6 + (1, 11), 1),
        ("Balanced", (0,) * 4 + (2,) * 4, 1),
        ("All ties", (1,) * 8, 1),
        ("Family", (0,) * 7 + (11,), 2),
    ],
)
def test_hand_calculation(case: str, candidate: tuple[int, ...], endpoints: int) -> None:
    """Compare the published counts, upper tail and decision with a separate enumeration."""
    baseline = (1,) * 8
    gains = [a - b for a, b in zip(baseline, candidate, strict=True)]
    wins = sum(g > 0 for g in gains)
    losses = sum(g < 0 for g in gains)
    ties = gains.count(0)
    assert wins + losses + ties == len(baseline)
    if case == "Wins":
        assert Fraction(sum(gains), len(gains)) == Fraction(-3, 8)

    tail = "Withheld"
    decision = "Descriptive only"
    if endpoints == 1 and wins + losses:
        outcomes = list(product((0, 1), repeat=wins + losses))
        p = Fraction(sum(sum(signs) >= wins for signs in outcomes), len(outcomes))
        tail = str(p)
        decision = "Reject" if p <= Fraction(1, 20) else "Do not reject"

    rows = [line for line in GUIDE.read_text().splitlines() if line.startswith(f"| {case} |")]
    assert rows == [f"| {case} | {endpoints} | {wins} | {losses} | {ties} | {tail} | {decision} |"]


def test_review_routes() -> None:
    """Keep the decision reachable from both entry points."""
    for name in ("README.md", "sampling.md"):
        assert "](inference.md)" in GUIDE.with_name(name).read_text()
