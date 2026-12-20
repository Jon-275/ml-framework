"""Reconcile the public opportunity example with an integer-score calculation."""

from collections import defaultdict
from datetime import date, timedelta
from fractions import Fraction
from math import isclose
from statistics import mean
from typing import Any

from ml_delivery import business_baseline

from examples.public_inputs import read
from examples.replay_opportunities import Deal, freeze, replay

# Excluded, unscored, scored, events, incumbent hits, candidate hits.
EXPECTED = (
    (6287, 1063, 1450, 330, 26, 25),
    (6387, 1069, 1344, 346, 24, 35),
    (6495, 1073, 1232, 375, 26, 41),
    (6621, 1075, 1104, 397, 26, 60),
    (6744, 1078, 978, None, None, None),
)


def require(ok: bool) -> None:
    """Stop before printing any partial result."""
    if not ok:
        raise ValueError("Opportunity replay disagrees with the reference calculation")


def reconcile(rows: list[Deal], result: dict[str, Any], slots: int) -> float:
    """Compare exact dated wins, score bins and equally weighted account errors."""
    errors: dict[str, list[Fraction]] = defaultdict(list)
    require(len(result["weeks"]) == 5 and result["authorized"] is False)
    for week, data in enumerate(result["weeks"]):
        day = date(2017, 11, 6) + timedelta(weeks=week)
        eligible = [r for r in rows if (r.engaged or date.max) <= day < (r.closed or date.max)]
        scored = [r for r in eligible if r.account]
        require(
            (
                data["day"],
                data["capacity"],
                data["excluded"],
                data["eligible"],
                data["scored"],
                data["unscored"],
                data["accounts"],
            )
            == (
                str(day),
                slots,
                len(rows) - len(eligible),
                len(eligible),
                len(scored),
                len(eligible) - len(scored),
                len({r.account for r in scored}),
            )
        )
        # Check the chosen IDs in memory before consulting any labels. Keep even
        # the last week's private rankings out of the aggregate report.
        frozen, _, _ = freeze(rows, day, slots)
        for method in ("reference", "candidate"):
            chosen = sorted(
                scored,
                key=lambda r: (
                    (r.engaged or date.max) > day - timedelta(days=30)
                    if method == "reference"
                    else (r.engaged or date.max) <= day - timedelta(days=30),
                    r.key,
                ),
            )[:slots]
            actual_list = business_baseline._rank(
                frozen, "reference" if method == "reference" else "candidate"
            )
            require(actual_list.selected == {r.entity for r in chosen})
        if week == 4:
            require(
                data["immature"] == len(scored)
                and all(data[k] is None for k in ("events", "candidate", "reference"))
            )
            continue
        wins = {r.key for r in scored if r.won and r.closed and 1 <= (r.closed - day).days <= 30}
        require(data["events"] == len(wins) and not data["immature"])
        scores: dict[str, dict[str, int]] = {"reference": {}, "candidate": {}}
        for row in scored:
            if not row.engaged or not row.account:
                raise ValueError("Missing scoring inputs")
            recent = row.engaged > day - timedelta(days=30)
            old, new = (15, 35) if recent else (25, 15)
            scores["reference"][row.key] = old
            scores["candidate"][row.key] = new
            actual = 100 * int(row.key in wins)
            errors[row.account].append(Fraction((old - actual) ** 2 - (new - actual) ** 2, 10000))
        for name, points in scores.items():
            selected = sorted(points, key=lambda k: (-points[k], k))[:slots]
            hits = len(wins.intersection(selected))
            side = data[name]
            require(side["hits"] == hits and side["recall"] == (hits / len(wins) if wins else None))
            calibration = []
            for score in sorted(set(points.values())):
                keys = {key for key, value in points.items() if value == score}
                calibration.append([score / 100, len(keys), len(wins & keys) / len(keys)])
            require(side["calibration"] == calibration)
    paired = result["paired_brier"]
    require(paired["lower_95"] is None and "unsupported dependence" in paired["blockers"])
    require(paired["pairs"] == sum(map(len, errors.values())) and paired["accounts"] == len(errors))
    gain = float(mean(mean(values) for values in errors.values()))
    require(isclose(gain, paired["mean"], rel_tol=0, abs_tol=1e-14))
    return gain


def main() -> None:
    """Reconcile the pinned weekly register and report aggregate evidence only."""
    raw, _, _ = read()
    rows = [
        Deal(
            key,
            account or None,
            date.fromisoformat(start) if start else None,
            date.fromisoformat(end) if end else None,
            stage == "Won",
        )
        for key, _, _, account, stage, start, end, _ in raw
    ]
    result = replay(rows, 100)
    gain = reconcile(rows, result, 100)
    for week, expected in zip(result["weeks"], EXPECTED, strict=True):
        values = (
            week["excluded"],
            week["unscored"],
            week["scored"],
            week["events"],
            *(week[k]["hits"] if week[k] else None for k in ("reference", "candidate")),
        )
        require(values == expected)
    require(len(rows) == 8800 and round(gain, 6) == -0.003171)
    print(f"Matched four mature weeks and withheld the fifth. Mean paired Brier gain {gain:.9f}.")


if __name__ == "__main__":
    main()
