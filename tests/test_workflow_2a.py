"""Verify retries, cancellations and deadlines on the real execution ledger."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ml_adapters import workflow_ledger as ledger
from ml_contracts.workflow import RequestBinding

SEALED = RequestBinding.model_validate_json(
    (Path(__file__).parent / "fixtures/workflow/binding.json").read_bytes()
)


def approved(binding: RequestBinding) -> bool:
    """Check full synthetic identity."""
    return binding == SEALED


@given(st.lists(st.sampled_from(["cancel", "claim", "stop", "reload"]), min_size=1, max_size=10))
@settings(deadline=None, max_examples=12)
def test_cancel_sequences(events: list[str]) -> None:
    """Terminal cancellation is permanent. Superseded claims cannot publish."""
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        row = ledger.bind_request(root, SEALED, authorize=approved)
        state = "queued"
        for event in events:
            if event == "claim" and state == "queued":
                row = ledger.claim_request(
                    root, row, "one", datetime.now(UTC) + timedelta(minutes=2), authorize=approved
                )
                state = "running"
            elif event == "cancel":
                old = row
                row = ledger.change_job(
                    root, "demo", "cancel1", "cancel", row.job_id, authorize=approved
                )
                if state == "queued":
                    state = "cancelled"
                elif state == "running":
                    state = "cancelling"
                    with pytest.raises(ledger.StaleClaim):
                        ledger.finish_request(root, old, authorize=approved, failure="INTERRUPTED")
            elif event == "stop" and state in {"running", "cancelling"}:
                row = ledger.reconcile(root, row, authorize=approved)
                state = "cancelled" if state == "cancelling" else "interrupted"
            row = ledger.request_status(
                root, "demo", request_id=SEALED.request_id, authorize=approved
            )
            assert row.state == state


def test_job(tmp_path: Path) -> None:
    """An explicit retry keeps the absolute budget and prior attempts after restart."""
    now = datetime(2026, 12, 22, tzinfo=UTC)
    with patch.object(ledger, "_now", return_value=now) as clock:
        queued = ledger.bind_request(tmp_path, SEALED, authorize=approved)
        deadline = now + timedelta(seconds=120)
        first = ledger.claim_request(tmp_path, queued, "one", deadline, authorize=approved)
        assert first.run_id and first.attempt_id
        held = ledger.reconcile(tmp_path, first, authorize=approved)
        assert held.state == "interrupted"
        with pytest.raises(ValueError):
            ledger.change_job(
                tmp_path,
                "demo",
                "retry",
                "retry",
                first.run_id,
                authorize=approved,
                limit=1,
                backoff=1,
            )
        clock.return_value = now + timedelta(seconds=5)
        second = ledger.change_job(
            tmp_path, "demo", "retry", "retry", first.run_id, authorize=approved, limit=1, backoff=1
        )
        assert second.state == "queued"
        claim = ledger.claim_request(
            tmp_path, second, "two", deadline + timedelta(hours=1), authorize=approved
        )
        assert claim.lease_until == deadline and claim.generation == 2
        assert claim.attempt_id != first.attempt_id and claim.run_id == first.run_id
        assert (
            ledger.request_status(tmp_path, "demo", attempt_id=first.attempt_id, authorize=approved)
            == held
        )
        assert (
            ledger.request_status(tmp_path, "demo", request_id="retry", authorize=approved) == claim
        )
        assert (
            ledger.change_job(
                tmp_path,
                "demo",
                "retry",
                "retry",
                first.run_id,
                authorize=approved,
                limit=1,
                backoff=1,
            )
            == claim
        )
        with pytest.raises(ledger.RequestConflict):
            ledger.change_job(tmp_path, "demo", "retry", "cancel", first.job_id, authorize=approved)
        clock.return_value = deadline
        with pytest.raises(ledger.StaleClaim):
            ledger.finish_request(tmp_path, claim, authorize=approved, failure="INTERRUPTED")
        assert ledger.reconcile(tmp_path, claim, authorize=approved).state == "failed"


def test_disconnected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The client can disappear after acceptance. Run from frozen bytes, once."""
    from ml_delivery import Workflow
    from ml_delivery.intake_example import init_decision

    init_decision(tmp_path / "demo", rows=1500)
    monkeypatch.chdir(tmp_path / "demo")
    design = Workflow.draft(template="renewal", workspace="jobs")
    accepted = design.submit(request_id="batch01")
    job = accepted.require_job_id()
    assert design.submit(request_id="batch01").require_job_id() == job
    session = Workflow.open(workspace="jobs")
    assert session.wait(job_id=job, timeout=0).timed_out
    with pytest.raises(ValueError):
        session.wait(job_id=job, timeout=0).require_success()
    Path("example.csv").unlink()
    done = session.worker(once=True).require_success()
    assert done.job_id == job
    assert session.wait(job_id=job, timeout=0).require_success().analysis_id == done.analysis_id
    assert session.cancel(job_id=job, request_id="late").state == "succeeded"
    assert session.status(request_id="batch01").require_run_id() == done.require_run_id()


def test_cancel_before_pickup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An acknowledged cancellation leaves no claim or candidate artifact."""
    from ml_delivery import Workflow
    from ml_delivery.intake_example import init_decision

    init_decision(tmp_path / "demo", rows=1500)
    monkeypatch.chdir(tmp_path / "demo")
    job = (
        Workflow.draft(template="renewal", workspace="jobs").submit(request_id="b").require_job_id()
    )
    session = Workflow.open(workspace="jobs")
    for _ in range(2):
        assert session.cancel(job_id=job, request_id="stop").state == "cancelled"
    assert session.status(request_id="stop").run_id is None
    with pytest.raises(LookupError):
        session.worker(once=True)


def test_typed_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The agent can identify conflicting jobs without parsing messages."""
    from ml_delivery import Workflow
    from ml_delivery.cli import main
    from ml_delivery.intake_example import init_decision

    init_decision(tmp_path / "project", rows=1500)
    monkeypatch.chdir(tmp_path / "project")
    design = Workflow.draft(template="renewal", workspace="jobs")
    design.submit(request_id="batch")
    design.edit(field="model.parameters.max_iter", value=400).export("new.yaml", request_id="save")
    assert (
        main(
            [
                "--workspace",
                "jobs",
                "workflow",
                "--json",
                "submit",
                "new.yaml",
                "--request-id",
                "batch",
            ]
        )
        == 2
    )
    captured = capsys.readouterr()
    assert not captured.out and '"CONFLICT"' in captured.err and '"batch"' in captured.err
