"""Check pinned drift signals, temporal support and local alert reconciliation."""

import json
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path

import pytest
from ml_contracts.workflow import Monitor, WorkflowSpec
from ml_delivery import intake

START = datetime(2020, 1, 2, tzinfo=UTC)
DAY = timedelta(days=1)


def _plan(i: int) -> Monitor:
    """Bind a half-open day against one immutable reference."""
    return Monitor(
        mode="compare_windows",
        reference_run="fit",
        score_run=f"day{i}",
        reference_start=START - DAY,
        reference_end=START,
        observe_start=START + DAY * i,
        observe_end=START + DAY * (i + 1),
        as_of=START + DAY * (i + 1),
        input_edges=(25.0, 50.0, 75.0),
        score_edges=(0.25, 0.5, 0.75),
        statistic="total_variation",
        alert_above=0.2,
        recover_below=0.1,
        min_units=8,
        alert="once_per_episode",
    )


def test_c12(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a later mature quiet window closes the original episode once."""
    from sqlite3 import Connection

    from ml_adapters import monitor_ledger
    from ml_delivery.workflow_monitor import commit_window, reconcile_window
    from ml_framework.monitoring import Signals, WindowPoint, compare_windows

    def window(i: int, value: float, *, late: bool = False) -> tuple[WindowPoint, ...]:
        """Use eight distinct observations on each side."""
        return tuple(
            WindowPoint(
                key=f"{i}-{j}",
                unit=str(j),
                at=START + i * DAY,
                feature=value,
                prediction=0.7,
                actual=float(j % 2),
                mature=START + (i + 1 + int(late)) * DAY,
                available=START + (i + 1 + int(late)) * DAY,
            )
            for j in range(8)
        )

    def measured(i: int, x: float, late: bool = False) -> bytes:
        """Pin one stream."""
        return (
            compare_windows(
                window(-1, 1),
                window(i, x, late=late),
                _plan(i),
                task="classification",
                model_digest="a" * 64,
                population="fixture",
            )
            .model_dump_json()
            .encode()
        )

    first = measured(0, 1)
    breach = measured(1, 91)
    changed = measured(0, 3)
    assert commit_window(tmp_path, first).active == ()

    original = monitor_ledger._readback
    attempts = 0

    def fail(db: Connection, stream: str) -> tuple[list[Signals], monitor_ledger.Receipt]:
        """Stop after writing but before the transaction commits."""
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            raise RuntimeError("lost writer")
        return original(db, stream)

    with monkeypatch.context() as instrument:
        instrument.setattr(monitor_ledger, "_readback", fail)
        with pytest.raises(RuntimeError):
            commit_window(tmp_path, breach)
    active = commit_window(tmp_path, breach)
    assert active.active == ("input",) and len(active.alerts) == 1 and active.generation == 2
    with pytest.raises(ValueError):
        commit_window(tmp_path, changed)
    with pytest.raises(ValueError):
        reconcile_window(tmp_path, changed, expected_generation=1)
    with pytest.raises(ValueError, match="reference"):
        commit_window(tmp_path, first.replace(b"a" * 64, b"c" * 64))
    corrected = reconcile_window(tmp_path, changed, expected_generation=2)
    assert corrected.changed and corrected.active == ("input",)
    for replay in (changed, first, breach, breach):
        assert commit_window(tmp_path, replay) == corrected
    with pytest.raises(ValueError):
        commit_window(tmp_path, measured(3, 1))
    assert commit_window(tmp_path, measured(2, 1, True)).active == ("input",)
    final = commit_window(tmp_path, measured(3, 1))
    assert final == commit_window(tmp_path, measured(3, 1))
    assert final.active == () and [a.kind for a in final.alerts] == ["opened", "recovered"]
    for task in ("classification", "regression", "forecasting", "clustering"):
        reference = window(-1, 1)
        current = window(0, 91)
        if task == "forecasting":
            with pytest.raises(ValueError, match="lead"):
                compare_windows(
                    reference,
                    current,
                    _plan(0),
                    task=task,
                    model_digest="a" * 64,
                    population="fixture",
                )
            reference = tuple(r.model_copy(update={"lead": 1}) for r in reference)
            current = tuple(r.model_copy(update={"lead": 1}) for r in current)
        if task == "clustering":
            reference = tuple(
                r.model_copy(update={"actual": None, "prediction": 0.0}) for r in reference
            )
            current = tuple(
                r.model_copy(update={"actual": None, "prediction": 0.0}) for r in current
            )
        result = compare_windows(
            reference, current, _plan(0), task=task, model_digest="a" * 64, population="fixture"
        )
        assert result.input_shift == 1 and result.score_shift == 0
        assert (result.loss is None) == (task == "clustering")
    delayed = compare_windows(
        window(-1, 1),
        window(0, 1, late=True),
        _plan(0),
        task="classification",
        model_digest="a" * 64,
        population="fixture",
    )
    assert delayed.loss is None and delayed.immature == 8
    withheld = tuple(
        p.model_copy(update={"actual": 1 - p.actual})
        for p in window(0, 1, late=True)
        if p.actual is not None
    )
    assert delayed == compare_windows(
        window(-1, 1),
        withheld,
        _plan(0),
        task="classification",
        model_digest="a" * 64,
        population="fixture",
    )
    with pytest.raises(ValueError):
        Signals.model_validate(delayed.model_copy(update={"loss": 0.0}))


def test_monitor_fixture(tmp_path: Path) -> None:
    """Compare frozen validation features to eight verified later scores without labels."""
    from ml_delivery.model_io import _check_panel
    from ml_delivery.workflow_model import fit_bundle, predict_panel
    from ml_delivery.workflow_monitor import inspect_window, monitor
    from ml_delivery.workflow_score import score
    from ml_framework.promotion_evidence import assemble_analysis

    draft = json.loads((Path(__file__).parent / "fixtures/workflow/renewal.json").read_bytes())
    fit = WorkflowSpec.model_validate_json(json.dumps(draft))
    folder = tmp_path / "fixture"
    intake.init_decision(folder, rows=1500)
    raw = (folder / "example.csv").read_bytes()
    bundle = fit_bundle(fit, raw)
    prior = predict_panel(fit, raw, bundle)
    digest = sha256(bundle).hexdigest()
    at = "1994-02-10T00:00:00Z"
    draft["data"].update(
        source="batch.csv",
        cutoff=at,
        target=None,
        positive=None,
        mature_at=None,
        expected_rows=8,
        totals=[],
        fields=draft["data"]["fields"][:-1],
    )
    draft.update(
        mode="score",
        split={"strategy": "batch"},
        model={"task": "classification", "artifact_run": "fit"},
        evaluation={"primary": None, "baseline": None},
    )
    batch = WorkflowSpec.model_validate_json(json.dumps(draft))
    source = (
        "Account,Date,Sessions,Known\n"
        + "\n".join(
            f"synthetic-private-{i:03d},{at},{v},{at}"
            for i, v in enumerate((1, 3, 5, 10, 12, 17, 23, 26))
        )
    ).encode()
    scored = score(batch, source, fit_spec=fit, bundle=bundle, model_digest=digest)
    policy = _plan(0).model_dump(mode="json")
    policy.update(
        reference_start="1992-06-19T00:00:00Z",
        reference_end="1993-04-15T00:00:00Z",
        observe_start=at,
        observe_end="1994-02-11T00:00:00Z",
        as_of="1994-02-11T00:00:00Z",
    )
    draft.update(mode="monitor", monitoring=policy)
    spec = WorkflowSpec.model_validate_json(json.dumps(draft))

    def compare(model: str) -> bytes:
        """Pass independently pinned artifacts without fitting or scoring."""
        return monitor(
            spec,
            source,
            fit_spec=fit,
            fit_source=raw,
            fit_panel=prior,
            score_spec=batch,
            score_panel=scored,
            model_digest=model,
        )

    panel = compare(digest)
    _check_panel(panel, inspect_window(spec, source))
    saved = json.loads(panel)
    assert saved["input_shift"] == pytest.approx(0.665) and saved["loss"] is None
    with pytest.raises(ValueError):
        compare("0" * 64)
    record = assemble_analysis(
        run_id="monitor",
        spec=spec,
        config_id=spec.digest(),
        source_digest=sha256(source).hexdigest(),
        runtime_digest="2" * 64,
        model_digest=digest,
        panel=panel,
        elapsed_seconds=0.1,
    )
    assert record.modules.C12.status == "available" and record.decision.verdict == "unavailable"
    assert (
        "0.665" in record.canonical().decode()
        and "synthetic-private-007" not in record.canonical().decode()
    )
