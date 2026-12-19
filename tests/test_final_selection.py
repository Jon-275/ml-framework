"""M15c. Prove the final source opens only after a committed single-use claim."""

import hashlib
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median
from threading import Event
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from ml_adapters.control import LockBusyError, coordinator_lock
from ml_contracts import ModelContract, canonical_digest
from ml_delivery import assessment
from ml_delivery import selection as search
from ml_framework import training_steps
from ml_framework.tabular import make_regressor, regression_values
from sklearn.linear_model import Ridge
from tests.test_search_resume import PLAN, ROWS, START

POINTS = tuple(START + timedelta(days=i) for i in range(16, 20))


@dataclass
class Cohort:
    """A trusted, disposable simulated source and its one-use admission ticket."""

    root: Path
    plan: assessment.Plan
    winner: ModelContract
    ledger: str
    calls: list[str] = field(default_factory=list)
    fault: str = ""

    def read(self) -> tuple[tuple[datetime, float], ...]:
        """Produce the synthetic outcomes only after spending the ticket."""
        gate = self.root / "final"
        assert not (gate / "ready").exists()
        assert (gate / "spent").read_text() == self.plan.digest()
        self.calls.append("read")
        if self.fault == "reader":
            raise OSError("PRIVATE")
        keys = POINTS if self.fault != "duplicate" else (*POINTS[:-1], POINTS[0])
        return tuple((t, float((t - START).days)) for t in keys)

    def review(self) -> assessment.Assessment:
        """Inspect an existing receipt or spend the only ticket before starting the fit."""
        original = Ridge.fit

        def observed(model: Ridge, x: object, y: np.ndarray) -> Ridge:
            """Witness the estimator invocation itself, including any duplicate fit."""
            gate = self.root / "final"
            assert not (gate / "ready").exists()
            assert (gate / "spent").read_text() == self.plan.digest()
            self.calls.append("fit")
            if self.fault == "fit":
                raise ValueError("PRIVATE")
            return original(model, x, y)

        with coordinator_lock(self.root), patch.object(Ridge, "fit", observed):
            try:
                return self._review()
            except (OSError, ValueError, sqlite3.Error, ArithmeticError):
                raise ValueError(
                    "Final result withheld. Preserve the claim and obtain fresh outcomes."
                ) from None

    def _review(self) -> assessment.Assessment:
        """Fail closed on any mismatch, including a receipt from another selection."""
        gate = self.root / "final"
        if (
            self.ledger != ledger_digest(self.root)
            or self.plan.model_digest != self.winner.digest()
        ):
            raise ValueError("different selection")
        key = self.plan.digest()
        if (gate / "spent").exists():
            if (gate / "spent").read_text() != key or (gate / "ready").exists():
                raise ValueError("invalid claim")
            saved = assessment.inspect_result(self.root, (gate / "receipt").read_text())
            if saved.plan_digest != key:
                raise ValueError("different report")
            return saved
        if (gate / "ready").read_text() != key or (gate / "receipt").exists():
            raise ValueError("invalid ticket")
        (gate / "ready").rename(gate / "spent")
        handle = os.open(gate, os.O_RDONLY)
        try:
            os.fsync(handle)
        finally:
            os.close(handle)

        fit = make_regressor(self.winner.algorithm, self.winner.dataset)
        train = ROWS[["x"]].copy()
        y = ROWS.y.to_numpy(copy=True)
        training_steps.fit_features(train, lambda x: fit.fit(x, y))
        inputs = pd.DataFrame({"x": [float((t - START).days) for t in POINTS]}, index=POINTS)
        values = regression_values(fit, inputs)
        labels = self.read()
        if tuple(t for t, _ in labels) != tuple(m.cutoff for m in self.plan.population):
            raise ValueError("wrong label keys")
        predictions = []
        for member, instant, value, (_, actual) in zip(
            self.plan.population, inputs.index, values, labels, strict=True
        ):
            assert member.cutoff == instant
            period = (instant - START).days
            assert value == pytest.approx(5 + (period - 5) * 11 / 11.001, abs=1e-12)
            predictions.append(
                assessment.Prediction(
                    key=member.key,
                    actual=actual,
                    candidate=float(value),
                    reference=float(median(y)),
                )
            )
        if self.fault == "publication":
            with patch.object(assessment, "_save", side_effect=OSError("PRIVATE")):
                assessment.evaluate(self.root, key, tuple(predictions))
        result = assessment.evaluate(self.root, key, tuple(predictions))
        if self.fault == "receipt":
            raise OSError("PRIVATE")
        assessment._save(gate / "receipt", result.digest())
        return assessment.inspect_result(self.root, result.digest())


def ledger_digest(root: Path) -> str:
    return hashlib.sha256((root / "search.json").read_bytes()).hexdigest()


def prepare(root: Path) -> Cohort:
    gate = root / "final"
    gate.mkdir(mode=0o700)
    pin = search.freeze(PLAN, ROWS)
    selected = search.run(root, PLAN, ROWS, pin)
    assert selected.winner is not None and selected.ordinal == 1
    ledger = ledger_digest(root)
    population = tuple(
        assessment.Member(
            key=f"period-{i}",
            entity="series",
            group="all",
            cutoff=t,
            available=t,
            outcome_at=t + timedelta(hours=36),
            mature_at=t + timedelta(hours=36),
        )
        for i, t in enumerate(POINTS, 16)
    )
    plan = assessment.Plan(
        population=population,
        train_entities=("series",),
        split="temporal",
        training_end=PLAN.as_of,
        evaluation_time=START + timedelta(days=21),
        metric="mae",
        unit="period",
        model_digest=selected.winner.digest(),
        reference_digest=canonical_digest(["training-median", 5.0]),
        snapshot_digest=canonical_digest([pin, ledger, selected.ordinal, "synthetic-v1"]),
        required_groups=("all",),
        min_units=2,
        min_rows=4,
        min_group_units=1,
        gain_required=0.0,
        seed=42,
    )
    key = assessment.freeze(root, plan)
    assessment._save(gate / "ready", key)
    return Cohort(root, plan, selected.winner, ledger)


def test_alternate_selection_and_mismatched_plan(tmp_path: Path) -> None:
    cohort = prepare(tmp_path)
    answer = cohort.review()
    with pytest.raises(FileExistsError):
        prepare(tmp_path)
    with patch.object(cohort, "winner", PLAN.candidates[0]), pytest.raises(ValueError):
        cohort.review()
    changed = cohort.plan.model_copy(update={"seed": 7})
    with patch.object(cohort, "plan", changed), pytest.raises(ValueError):
        cohort.review()
    with patch.object(search, "run", side_effect=AssertionError):
        assert cohort.review() == answer
    (tmp_path / "search.json").write_bytes(b"stale")
    with pytest.raises(ValueError):
        cohort.review()
    assert cohort.calls == ["fit", "read"]


def test_seal_and_recover(tmp_path: Path) -> None:
    cohort = prepare(tmp_path)
    saved = (tmp_path / "search.json").read_bytes()
    with patch.object(assessment, "evaluate", wraps=assessment.evaluate) as count:
        result = cohort.review()
        assert result.reference_loss == 12.5
        assert result.candidate_loss == pytest.approx(12.5 * 0.001 / 11.001, abs=1e-12)
        assert (result.rows, result.units) == (4, 1)
        assert "insufficient independent units" in result.blockers
        for _ in range(3):
            assert cohort.review() == result
        assert count.call_count == 1
    assert cohort.calls == ["fit", "read"]
    assert (tmp_path / "search.json").read_bytes() == saved
    assert assessment.inspect_result(tmp_path, result.digest()) == result
    (tmp_path / "assessments" / "results" / result.digest()).write_bytes(b"PRIVATE")
    with pytest.raises(ValueError, match="withheld"):
        cohort.review()
    assert cohort.calls == ["fit", "read"]


@pytest.mark.parametrize("fault", ["fit", "reader", "duplicate", "publication", "receipt"])
def test_fail_closed(tmp_path: Path, fault: str) -> None:
    cohort = prepare(tmp_path)
    saved = (tmp_path / "search.json").read_bytes()
    cohort.fault = fault
    with pytest.raises(ValueError, match="withheld") as error:
        cohort.review()
    assert "PRIVATE" not in str(error.value)
    assert cohort.calls == (["fit"] if fault == "fit" else ["fit", "read"])
    cohort.fault = ""
    original = list(cohort.calls)
    for _ in range(3):
        with pytest.raises(ValueError, match="withheld"):
            cohort.review()
    assert (tmp_path / "final" / "spent").read_text() == cohort.plan.digest()
    assert not (tmp_path / "final" / "receipt").exists()
    if fault in {"publication", "receipt"}:
        from contextlib import closing

        from ml_contracts.sqlite import connect_sqlite

        with closing(
            connect_sqlite(tmp_path / "assessments" / "audit.sqlite", read_only=True)
        ) as db:
            claims = db.execute("SELECT plan,result FROM claims").fetchall()
        assert len(claims) == 4 and len(set(claims)) == 1
        assert claims[0][0] == cohort.plan.digest() and claims[0][1]
    assert (tmp_path / "search.json").read_bytes() == saved
    assert cohort.calls == original


def test_competing_readers(tmp_path: Path) -> None:
    cohort = prepare(tmp_path)
    entered = Event()
    finish = Event()
    read = cohort.read

    def blocked() -> tuple[tuple[datetime, float], ...]:
        entered.set()
        assert finish.wait(10)
        return read()

    with patch.object(cohort, "read", side_effect=blocked), ThreadPoolExecutor(1) as pool:
        active = pool.submit(cohort.review)
        try:
            assert entered.wait(10)
            with pytest.raises(LockBusyError):
                cohort.review()
        finally:
            finish.set()
        answer = active.result(timeout=10)
    assert cohort.review() == answer
    assert cohort.calls == ["fit", "read"]


def test_reordered_retries_after_lost_acknowledgment(tmp_path: Path) -> None:
    import random

    cohort = prepare(tmp_path)
    ledger = (tmp_path / "search.json").read_bytes()
    original = cohort.review()
    # Discard the in-memory reader. Restart from the retained assignment and durable ticket.
    restarted = Cohort(tmp_path, cohort.plan, cohort.winner, cohort.ledger)
    actions = ["retry", "other", "changed"] * 5
    random.Random(42).shuffle(actions)
    with (
        patch.object(search, "run", side_effect=AssertionError),
        patch.object(assessment, "evaluate", side_effect=AssertionError),
    ):
        for action in actions:
            if action == "other":
                with (
                    patch.object(restarted, "winner", PLAN.candidates[0]),
                    pytest.raises(ValueError),
                ):
                    restarted.review()
            elif action == "changed":
                with patch.object(restarted, "ledger", "a" * 64), pytest.raises(ValueError):
                    restarted.review()
            else:
                assert restarted.review() == original
    assert not restarted.calls and (tmp_path / "search.json").read_bytes() == ledger
    assert (tmp_path / "final" / "receipt").read_text() == original.digest()


def test_damaged_or_missing_ticket(tmp_path: Path) -> None:
    cohort = prepare(tmp_path)
    gate = tmp_path / "final"
    (gate / "ready").write_text("unbound")
    with pytest.raises(ValueError):
        cohort.review()
    (gate / "ready").unlink()
    with pytest.raises(ValueError):
        cohort.review()
    assert not cohort.calls


def test_ticket_sync_failure(tmp_path: Path) -> None:
    cohort = prepare(tmp_path)
    with (
        patch.object(os, "fsync", side_effect=OSError("PRIVATE")),
        pytest.raises(ValueError, match="withheld"),
    ):
        cohort.review()
    with pytest.raises(ValueError, match="withheld"):
        cohort.review()
    assert not cohort.calls
    assert (tmp_path / "final" / "spent").read_text() == cohort.plan.digest()
