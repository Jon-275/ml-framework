"""Small independent examples for the proposed consumer protocols."""

import csv
from datetime import datetime
from pathlib import Path
from statistics import mean


CLOSE = Path(__file__).parent / "fixtures/budget-close.csv"


def test_close_reconciliation() -> None:
    with CLOSE.open(encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 4
    assert {r["center"] for r in rows} == {"east", "west"}
    assert {r["period"] for r in rows} == {"2026-01", "2026-02"}
    assert len({(r["center"], r["period"]) for r in rows}) == len(rows)
    assert all(r["currency"] == "USD" and r["basis"] == "accrual" for r in rows)
    assert sum(int(r["actual"]) for r in rows) == 50000
    assert sum(int(r["budget"]) for r in rows) == 52400
    assert sum(int(r["forecast"]) for r in rows) == 49800
    for r in rows:
        assert datetime.fromisoformat(r["budget_at"]) <= datetime.fromisoformat(r["forecast_at"])
        assert datetime.fromisoformat(r["forecast_at"]) < datetime.fromisoformat(r["known_at"])
    assert mean(abs(int(r["forecast"]) - int(r["actual"])) for r in rows) == 250
    assert mean(abs(int(r["budget"]) - int(r["actual"])) for r in rows) == 600


def test_reference_protocols_are_linked() -> None:
    roadmap = Path(__file__).resolve().parents[1] / "docs/roadmap"
    for name in ("pilots.md", "interfaces.md"):
        assert f"]({name})" in (roadmap / "README.md").read_text()
        assert (roadmap / name).is_file()
