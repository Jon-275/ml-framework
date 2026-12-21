"""Installed-only fixture for check_generation. All state belongs to the temporary trial."""

import json
import sys
from contextlib import closing
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from ml_adapters import authority
from ml_adapters.control import LeaseFence, StaleLeaseError, saved_run
from ml_adapters.registry import ReleaseRegistry
from ml_contracts import RetrainingNotice
from ml_contracts.scheduled_jobs import OutboxDrainJob, ScheduledJob, ScheduledJobContext
from ml_contracts.sqlite import connect_sqlite
from ml_delivery import __version__, assessment
from ml_delivery.demo import demo_model, demo_policy, synthetic_dataset
from ml_delivery.public_data import freeze_public
from ml_delivery.releases import freeze_reference, promote_run, proposed_change
from ml_delivery.run_evidence import Receipt, inspect_run
from ml_delivery.runner import RunResult, run_experiment
from ml_delivery.scheduling import JobScheduleSpec, Scheduler
from pydantic import JsonValue

DUE = datetime(2026, 1, 1, 9, tzinfo=UTC)
REVIEWER = "fixture"


def pin(root: Path, result: RunResult) -> Receipt:
    """Retain the exact successful attempt outside the stopped workspace."""
    saved = saved_run(root / "control.sqlite", result.run_id)
    return Receipt(result.run_id, saved.attempt, saved.binding, result.digest())


def recorded_inventory(root: Path, receipt: Receipt) -> str | None:
    """Read the bound inventory without importing newer APIs on the legacy interpreter."""
    if __version__ == "1.0.0":
        return None
    from ml_adapters.control import saved_inventory

    saved = saved_inventory(root / "control.sqlite", receipt.run_id, receipt.attempt)
    if saved is None:
        return None
    if saved.binding != receipt.binding or saved.result_digest != receipt.digest:
        raise ValueError("Inventory refers to another training attempt")
    return saved.digest()


def profile_delta(
    before: dict[str, str], after: dict[str, str]
) -> tuple[
    tuple[tuple[str, str, str], ...], tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]
]:
    """Derive exact installed changes from the two externally verified tabular profiles."""
    return (
        tuple(
            (k, before[k], after[k])
            for k in sorted(before.keys() & after.keys())
            if before[k] != after[k]
        ),
        tuple((k, after[k]) for k in sorted(after.keys() - before.keys())),
        tuple((k, before[k]) for k in sorted(before.keys() - after.keys())),
    )


def verify_inventory(
    root: Path, receipt: Receipt, version: str, expected: str | None, profiles: str | None = None
) -> None:
    """Preserve an inventoried run exactly and never backfill a legacy one."""
    if (expected is None) != (version == "1.0.0"):
        raise ValueError("Inventory pin inconsistent with producing version")
    if recorded_inventory(root, receipt) != expected:
        raise ValueError("Historical inventory changed")
    if expected is not None:
        from ml_delivery.run_evidence import inspect_inventory

        review = inspect_inventory(
            root, receipt, attempt_inventory_digest=expected, qualified_inventory_digest=None
        )
        packages = ("ml-adapters", "ml-contracts", "ml-delivery", "ml-framework", "ml-http")
        changed = tuple((name, version, __version__) for name in packages if version != __version__)
        added: tuple[tuple[str, str], ...] = ()
        removed: tuple[tuple[str, str], ...] = ()
        if profiles is not None:
            before, after = json.loads(profiles)
            changed, added, removed = profile_delta(before, after)
        if (
            review.changed != changed
            or review.added != added
            or review.removed != removed
            or review.environment != (("runtime",) if changed else ())
        ):
            raise ValueError("Unexpected environment change")


def create(root: Path) -> None:
    """Save a spent approval, a binary run and a legacy audit before the upgrade."""
    spec, frame = synthetic_dataset(300)
    frame["renewed"] = (frame["usage"] > 0).astype("int64")
    snap = freeze_public(root, spec, frame, {"version": 0}, DUE)["csv_snapshot"]
    model = demo_model(spec)
    policy = demo_policy(10)
    run_experiment(root, model, policy, snap, "draft")
    model = freeze_reference(root, model, policy, "draft").model_copy(
        update={"lifecycle": "active"}
    )
    old = run_experiment(root, model, policy, snap, "original")
    authority.enroll(root, model.model_id)
    change = proposed_change(root, model, "submit", "original")
    authority.approve(root, change, REVIEWER, DUE + timedelta(days=1))
    event = promote_run(root, model, policy, "original", "submit", reviewer=REVIEWER)
    assert event.activated and event.active
    plan, rows = assessment.example()
    audit = assessment.evaluate(root, assessment.freeze(root, plan), rows)
    receipt = pin(root, old)
    inventory = recorded_inventory(root, receipt)
    verify_inventory(root, receipt, __version__, inventory)
    Path("prior.json").write_text(
        json.dumps(
            dict(
                receipt=asdict(receipt),
                inventory=inventory,
                snapshot=snap,
                release=event.active.release_id,
                approval=change.digest(),
                report=audit.digest(),
            )
        )
    )
    Path("prior.bytes").write_bytes((root / "assessments/results" / audit.digest()).read_bytes())


def destination(key: str) -> None:
    """Keep a single durable effect by occurrence across both branches of the drill."""
    with closing(connect_sqlite(Path("destination.sqlite"))) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS calls(id TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS receipts(id TEXT PRIMARY KEY)")
        db.execute("INSERT INTO calls VALUES(?)", (key,))
        db.execute("INSERT OR IGNORE INTO receipts VALUES(?)", (key,))


def interrupt_or_retry(root: Path, mode: str) -> None:
    """Lose a reply after the effect, then expire and replace the original lease."""
    now = DUE
    events: list[str] = []

    class Receiver:
        """Keep notification delivery local."""

        def notify(self, notice: RetrainingNotice) -> None:
            """Remember every transition."""
            events.append(notice.event)

    def retry(job: ScheduledJob, context: ScheduledJobContext) -> dict[str, JsonValue]:
        """Only the second lease can commit during replacement."""
        assert context.attempt == 2
        with worker.journal._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                LeaseFence(context.occurrence_id, 1).check(db)
            except StaleLeaseError:
                pass
            else:
                raise AssertionError("Stale lease accepted")
            LeaseFence(context.occurrence_id, 2).check(db)
        destination(context.occurrence_id)
        return {"sent": 1}

    worker = Scheduler(
        root,
        clock=lambda: now,
        worker_id=mode,
        notifier=Receiver(),
        job_runners={"outbox-drain": retry},
    )
    if mode == "create":
        worker.register(
            JobScheduleSpec(
                schedule_id="demo",
                starts_at=DUE,
                timezone="UTC",
                job=OutboxDrainJob(outbox_path="outbox.db", provider="salesforce"),
            )
        )
        plan = worker.plan(DUE)
        (item,) = plan.items
        lease = worker._claim(item, plan)
        assert lease is not None and lease[0].occurrence_id == item.occurrence_id
        destination(item.occurrence_id)
        return
    now += timedelta(seconds=901)
    assert not worker.tick(DUE)
    now += timedelta(seconds=120)
    if mode != "reopen":
        assert len(worker.tick(DUE)) == 1 and events == ["failed", "completed"]
    else:
        assert not events
    assert not worker.tick(DUE)
    with worker.journal._connect() as db:
        (row,) = db.execute("SELECT occurrence_id,state,lease_generation,result FROM occurrences")
        assert row[1:3] == ("succeeded", 2) and row[3]
    with closing(connect_sqlite(Path("destination.sqlite"))) as db:
        assert db.execute("SELECT id FROM receipts").fetchall() == [(row[0],)]
        assert db.execute("SELECT id FROM calls").fetchall() == [(row[0],)] * (
            2 if mode == "upgrade" else 3
        )


def reconcile(root: Path, mode: str, previous: str, profiles: str | None = None) -> None:
    """Read both generations using retained identities and refuse historical backfill."""
    prior = json.loads(Path("prior.json").read_bytes())
    registry = ReleaseRegistry(root / "control.sqlite")
    original = Receipt(**prior["receipt"])
    old = inspect_run(root, original)
    verify_inventory(root, original, previous, prior["inventory"], profiles)
    active = registry.active(old.model_id)
    assert active and active.release_id == prior["release"] and active.generation == 1
    model = registry.authorized_release(old.model_id, active.release_id).model
    with registry.journal._connect() as db:
        assert authority.spent(db, old.model_id, "submit").digest() == prior["approval"]
        assert db.execute("SELECT count(*) FROM reserved_claims").fetchone() == (60,)
        assert db.execute("SELECT count(*) FROM release_events").fetchone() == (1,)
    plan, rows = assessment.example()
    audit = assessment.inspect_result(root, prior["report"])
    assert audit.plan_digest == plan.digest()
    assert (root / "assessments/results" / audit.digest()).read_bytes() == Path(
        "prior.bytes"
    ).read_bytes()
    if mode == "restore":
        return
    from ml_adapters.control import saved_inventory
    from ml_adapters.run_inventory import capture_inventory

    database = root / "control.sqlite"
    new = plan.model_copy(
        update={
            "population": tuple(
                item.model_copy(update={"entity": "new" + item.entity}) for item in plan.population
            )
        }
    )
    if mode == "interrupt":
        result = run_experiment(root, model, demo_policy(10), prior["snapshot"], "current")
        report = assessment.evaluate(root, assessment.freeze(root, new), rows)
        Path("new.json").write_text(
            json.dumps(dict(receipt=asdict(pin(root, result)), report=report.digest()))
        )
        path = root / "assessments/results" / report.digest()
        Path("new.bytes").write_bytes(path.read_bytes())
        path.unlink()
        return
    saved = json.loads(Path("new.json").read_bytes())
    receipt = Receipt(**saved["receipt"])
    if mode == "upgrade":
        retried = run_experiment(root, model, demo_policy(10), prior["snapshot"], "current")
        assert pin(root, retried) == receipt
    current = inspect_run(root, receipt)
    assert current.runtime_digest != old.runtime_digest and current.run_id != old.run_id
    inventory = saved_inventory(database, receipt.run_id, receipt.attempt)
    assert (
        inventory
        and inventory.binding == receipt.binding
        and inventory.result_digest == receipt.digest
    )
    assert inventory.inventory == capture_inventory()
    assert assessment.recover(root, plan.digest()) == audit
    assert assessment.recover(root, new.digest()).digest() == saved["report"]
    assert (root / "assessments/results" / saved["report"]).read_bytes() == Path(
        "new.bytes"
    ).read_bytes()


def main(mode: str, previous: str, candidate: str, profiles: str | None = None) -> None:
    """Use only private trial paths in an isolated, assertion-enabled interpreter."""
    if not __debug__ or not sys.flags.isolated or not Path(".generation-trial").is_file():
        raise ValueError("Use scripts.check_generation")
    assert __version__ == (previous if mode in ("create", "restore") else candidate)
    root = Path(
        {
            "create": "backup",
            "interrupt": "current",
            "upgrade": "current",
            "restore": "restored",
            "reopen": "current",
        }[mode]
    ).resolve()
    if mode == "create":
        create(root)
    else:
        reconcile(root, mode, previous, profiles)
    if mode != "interrupt":
        interrupt_or_retry(root, mode)


if __name__ == "__main__":
    with patch.object(authority, "_now", return_value=DUE):
        main(*sys.argv[1:])
