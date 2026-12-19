"""Durable daily schedules: replay time, catch-up coalescing, leases and backed-off retries.

A schedule runs one job a day under the schedule's one
:class:`~ml_contracts.RetrainingConfig` (INT-7, INT-10). The job is a model
retrain (:class:`ScheduleSpec`) or a GTM job (:class:`JobScheduleSpec`: an SLA
check or a CRM outbox drain, see :mod:`ml_contracts.scheduled_jobs`):

- ``schedules.next_due`` and each occurrence's ``next_attempt_at`` live in
  ``control.sqlite``, so a restart resumes the plan and any pending backoff.
- A worker claims an occurrence with a lease (owner, expiry and generation) in
  one write transaction, compare-and-set on the attempt number, and renews it
  while it runs. The generation is the lease's fencing token: every claim
  draws the next value of one workspace-wide counter, and every write made
  under the lease (renewal, stage checkpoint, result, failure and the
  activation itself) is conditional on that generation still being current,
  in the same transaction as the write. A job whose lease lapsed (its worker
  crashed) is failed with code ``lease_expired`` and retried after a backoff;
  a worker that finds its lease gone stops at its next checkpoint with code
  ``lease_lost``, and its activation write, if it gets that far, is refused
  with :class:`~ml_adapters.control.StaleLeaseError` and activates nothing.
- A failed attempt retries after ``RetrainingConfig.backoff_seconds`` and stops
  after ``max_attempts`` with code ``attempts_exhausted``; that final failure
  stays in ``schedule-status`` (it is never coalesced away).
- An attempt that runs past ``max_runtime_seconds`` (a live but hung job, which
  keeps renewing its lease) is failed with code ``timeout`` and its lease
  released; a hook (``on_timeout``) lets the daemon exit so its supervisor
  restarts it and the workspace job lock is freed.
- Fewer than ``min_samples`` really new labelled rows (by primary key) since
  the last completed retrain skip the job with code ``min_samples``.
- Every notice (completion, skip, failure, timeout) is written to the durable
  ``notices`` table in the same transaction as the attempt it describes, then
  delivered to the scheduler's :class:`~ml_contracts.RetrainingNotifier`
  after commit, with a timeout. A notice that fails is retried with backoff at
  every tick until delivered (at-least-once; ``notice_id`` identifies repeats).
- One stored schedule that cannot be planned is skipped with a
  ``schedule_invalid`` notice; the other schedules still run.

Leases need every worker to share one ``control.sqlite``. SQLite's locking
makes the compare-and-set atomic for processes on one host; it is not a
guarantee across hosts on a network file system (a network store is Phase 3).
The per-workspace ``model_job_lock`` is still taken around each tick.
"""

from __future__ import annotations

import json
import logging
import os
import random
import socket
import sqlite3
import threading
import uuid
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from importlib.metadata import entry_points
from pathlib import Path
from typing import Annotated, Literal, Self, TypedDict
from zoneinfo import ZoneInfo

import pandas as pd
from ml_adapters import SnapshotStore
from ml_adapters.control import (
    LeaseFence,
    RunJournal,
    coordinator_lock,
    model_job_lock,
    next_lease_generation,
)
from ml_adapters.control import LeaseLostError as LeaseLostError  # re-exported
from ml_contracts import (
    Contract,
    DatasetSpec,
    LogNotifier,
    ModelContract,
    PromotionPolicy,
    RetrainingConfig,
    RetrainingNotice,
    RetrainingNotifier,
    canonical_digest,
)
from ml_contracts.base import Identifier, SafeValueError
from ml_contracts.errors import WITHHELD, exception_type, withheld_error
from ml_contracts.retraining import DEFAULT_NOTIFY_TIMEOUT_SECONDS, RetrainingCode, deliver
from ml_contracts.scheduled_jobs import (
    JOB_RUNNER_GROUP,
    ScheduledJob,
    ScheduledJobContext,
    ScheduledJobError,
    ScheduledJobRunner,
)
from ml_framework.data import normalize, split_dataset
from ml_framework.forecasting import BacktestPlan
from pydantic import AwareDatetime, Field, JsonValue, model_validator

from .forecast_runner import forecast_runtime_digest, run_forecast
from .releases import FrozenReferenceMismatch, Result, TrainingEntityOverlap, promote_run
from .runner import factory_built, run_experiment, runtime_digest
from .tabular_runner import run_tabular

logger = logging.getLogger(__name__)

#: The error recorded on an attempt whose worker stopped renewing its lease.
ABANDONED = "abandoned worker"

#: Most delivery attempts of one notice before it is kept as ``dead``.
MAX_NOTICE_ATTEMPTS = 50
#: Delay before the first redelivery of a notice; it doubles per attempt.
NOTICE_RETRY_INITIAL_SECONDS = 30.0
#: Longest delay between redeliveries of a notice.
NOTICE_RETRY_MAX_SECONDS = 3_600.0
#: Tries to record a timed-out attempt before ending it unrecorded.
TIMEOUT_RECORD_TRIES = 3
#: Seconds each try waits for a lock on the control database.
TIMEOUT_RECORD_BUSY_SECONDS = 2.0
#: Seconds between tries.
TIMEOUT_RECORD_PAUSE_SECONDS = 1.0
#: Most notices one delivery pass sends.
NOTICE_BATCH = 100


class ScheduleSpec(Contract):
    """A daily retraining schedule: the model, its policy, source, time and retraining policy."""

    schedule_id: Identifier
    model: ModelContract
    policy: PromotionPolicy | None = None
    source_snapshot: Identifier
    starts_at: AwareDatetime
    timezone: str = "America/Los_Angeles"
    local_hour: Annotated[int, Field(ge=0, le=23)] = 9
    local_minute: Annotated[int, Field(ge=0, le=59)] = 0
    mode: Literal["static", "historical-replay"] = "static"
    retraining: RetrainingConfig = RetrainingConfig()
    forecast_plan: BacktestPlan | None = None

    @model_validator(mode="after")
    def coherent_schedule(self) -> Self:
        """The timezone exists and the model, policy, mode and forecast plan agree."""
        ZoneInfo(self.timezone)
        if self.model.lifecycle == "paused":
            raise ValueError("paused model cannot be scheduled")
        task = self.model.algorithm.task
        if task != "clustering" and self.policy is None:
            raise ValueError("scheduled predictive models require a policy")
        if self.policy and (
            self.policy.task != task
            or self.policy.model_id != self.model.model_id
            or self.model.promotion_policy_ref not in (None, self.policy.policy_id)
        ):
            raise ValueError("scheduled model and policy do not match")
        if (task == "forecasting") != (self.forecast_plan is not None):
            raise ValueError("forecasting schedules require a backtest plan; other tasks do not")
        if self.mode == "historical-replay" and self.model.dataset.split.strategy != "temporal":
            raise ValueError("historical replay requires real declared model-time ordering")
        return self


class JobScheduleSpec(Contract):
    """A daily schedule of a job that is not a model retrain: an SLA check or an outbox drain.

    ``retraining`` governs it like a retrain (attempts, backoff, lease,
    ``max_runtime_seconds``, catch-up); ``min_samples`` does not apply. The job
    runs through the runner registered for its ``kind`` (see
    :mod:`ml_contracts.scheduled_jobs`).
    """

    kind: Literal["job-schedule"] = "job-schedule"
    schedule_id: Identifier
    job: ScheduledJob
    starts_at: AwareDatetime
    timezone: str = "America/Los_Angeles"
    local_hour: Annotated[int, Field(ge=0, le=23)] = 9
    local_minute: Annotated[int, Field(ge=0, le=59)] = 0
    retraining: RetrainingConfig = RetrainingConfig()

    @model_validator(mode="after")
    def known_timezone(self) -> Self:
        """The timezone exists."""
        ZoneInfo(self.timezone)
        return self


#: Every schedule the scheduler runs.
Schedule = ScheduleSpec | JobScheduleSpec


def schedule_owner(spec: Schedule) -> str:
    """What ``schedules.model_id`` holds: the model, or ``job:<kind>:<schedule_id>``.

    One enabled schedule per model is allowed; a job schedule is its own owner.
    """
    if isinstance(spec, JobScheduleSpec):
        return f"job:{spec.job.kind}:{spec.schedule_id}"
    return spec.model.model_id


def due_on(day: date, spec: Schedule) -> datetime:
    """The UTC instant of the schedule's local time on ``day`` (DST-safe)."""
    zone = ZoneInfo(spec.timezone)
    local = datetime.combine(day, time(spec.local_hour, spec.local_minute))
    # Earlier fold for repeated times; shift a nonexistent time to first valid minute.
    for offset in range(181):
        candidate = (local + timedelta(minutes=offset)).replace(tzinfo=zone, fold=0)
        utc = candidate.astimezone(UTC)
        if utc.astimezone(zone).replace(tzinfo=None) == candidate.replace(tzinfo=None):
            return utc
    raise ValueError("could not resolve local schedule time")


def first_due(spec: Schedule) -> datetime:
    """The first due instant at or after ``starts_at``."""
    day = spec.starts_at.astimezone(ZoneInfo(spec.timezone)).date()
    due = due_on(day, spec)
    return due if due >= spec.starts_at else due_on(day + timedelta(days=1), spec)


def next_due(previous: datetime, spec: Schedule) -> datetime:
    """The due instant on the local day after ``previous``."""
    day = previous.astimezone(ZoneInfo(spec.timezone)).date() + timedelta(days=1)
    return due_on(day, spec)


def occurrence_id(spec: Schedule, due: datetime) -> str:
    """The stable id of the occurrence of ``spec`` due at ``due``."""
    return (
        "occ-"
        + canonical_digest({"schedule": spec.digest(), "due": due.astimezone(UTC).isoformat()})[:32]
    )


def load_schedule(payload: str | bytes) -> Schedule:
    """A :class:`ScheduleSpec` or :class:`JobScheduleSpec` from its JSON.

    A document with ``"kind": "job-schedule"`` is a job schedule; any other is
    a retrain. A retrain spec written before
    :class:`~ml_contracts.RetrainingConfig` has ``maximum_attempts`` and no
    ``retraining``. It keeps that many attempts and gets ``min_samples=1``
    (any new label: the gate it effectively had) until it is replaced; it
    gains the default backoff, lease and maximum runtime.

    Raises:
        ValueError: the JSON is not a valid spec, or gives both
            ``maximum_attempts`` and ``retraining``.
    """
    data = json.loads(payload)
    if isinstance(data, dict) and data.get("kind") == "job-schedule":
        return JobScheduleSpec.model_validate_json(payload)
    if isinstance(data, dict) and "maximum_attempts" in data:
        if "retraining" in data:
            raise SafeValueError(
                "maximum_attempts is replaced by retraining.max_attempts; give only retraining"
            )
        attempts = data.pop("maximum_attempts")
        data["retraining"] = {"max_attempts": attempts, "min_samples": 1}
        payload = json.dumps(data)
    return ScheduleSpec.model_validate_json(payload)


def discover_job_runners() -> dict[str, ScheduledJobRunner]:
    """Every job runner installed under :data:`~ml_contracts.scheduled_jobs.JOB_RUNNER_GROUP`.

    Omit ambiguous and broken providers. Discovery never loads a conflicting entry point.
    """
    return _runner_inventory()[0]


def _runner_inventory() -> tuple[dict[str, ScheduledJobRunner], set[str]]:
    """Count registrations before importing providers, even for a one-shot inventory."""
    points = tuple(entry_points(group=JOB_RUNNER_GROUP))
    counts = Counter(point.name for point in points)
    conflicts = {kind for kind, count in counts.items() if count > 1}
    public_kinds = {"sla-check", "outbox-drain"}
    if conflicts:
        # Only disclose the kinds the job contract accepts, never arbitrary metadata.
        affected = sorted(conflicts.intersection(public_kinds))
        logger.error(
            "Multiple scheduled job providers for %d job kinds. Affected jobs: %s. "
            "Other names withheld: %d.",
            len(conflicts),
            ", ".join(affected) or "none",
            len(conflicts) - len(affected),
        )
    runners: dict[str, ScheduledJobRunner] = {}
    for point in points:
        if point.name in conflicts:
            continue
        try:
            runners[point.name] = point.load()
        except Exception as error:  # a broken plugin must not stop the scheduler
            logger.error(
                "scheduled job runner %s did not load: %s",
                point.name if point.name in public_kinds else "(name withheld)",
                withheld_error(error),
            )
    return runners, conflicts


@dataclass(frozen=True)
class FrameSource:
    """A data source that serves one in-memory frame."""

    frame: pd.DataFrame

    def read(self, spec: DatasetSpec) -> pd.DataFrame:
        """The frame, normalised to ``spec``."""
        return normalize(self.frame, spec)


@dataclass(frozen=True)
class Lease:
    """A worker's claim on one occurrence attempt.

    ``generation`` is the fencing token: every claim draws a larger one from
    the workspace-wide counter, so a write guarded by ``(occurrence_id,
    generation)`` fails once another worker has taken the job over, even if
    the same owner name or attempt number were ever reused. ``claimed_at`` (on
    the scheduler's clock) starts the attempt's ``max_runtime_seconds``.
    """

    occurrence_id: str
    schedule_id: str
    attempt: int
    owner: str
    seconds: int
    generation: int
    claimed_at: datetime | None = None

    @property
    def fence(self) -> LeaseFence:
        """This lease's fencing token, for writes made outside the scheduler."""
        return LeaseFence(self.occurrence_id, self.generation)


def _utc_now() -> datetime:
    """The real wall clock in UTC."""
    return datetime.now(UTC)


def _stamp(value: datetime) -> str:
    """A UTC timestamp as the ISO text the control database stores."""
    return value.astimezone(UTC).isoformat()


class ActivationBlockedError(RuntimeError):
    """The promotion comparison was blocked; ``reason`` is the decision's code.

    Its message is fixed text and a closed set of codes, so unlike other
    exceptions it is safe to record in full.
    """

    def __init__(self, reason: str) -> None:
        """Keep the blocked decision's ``reason`` code."""
        super().__init__(f"model activation comparison blocked: {reason}")
        self.reason = reason


def failure_message(error: BaseException, step: RetrainingCode, lease: Lease) -> str:
    """What a failed attempt records, logs and notifies: never the exception's message.

    An exception's message can quote the rows the job read (a customer's email
    in a parse error, say), and this text goes to ``control.sqlite`` and to an
    ERROR log line. It therefore names only the exception type, the coded step,
    the occurrence and attempt, and where to look: ``schedule-status`` gives
    the occurrence's stage and ``snapshot_id``, to reproduce the job by hand
    with ``ml-delivery run`` on that snapshot. A
    :class:`~ml_contracts.scheduled_jobs.ScheduledJobError`, whose message is
    safe by contract, is recorded with its message.
    """
    if isinstance(error, ScheduledJobError):
        return (
            f"{error} (step {step} of occurrence {lease.occurrence_id} attempt {lease.attempt})"
        )[:2048]
    detail = f"; reason {error.reason}" if isinstance(error, ActivationBlockedError) else ""
    return (
        f"{exception_type(error)} at step {step} of occurrence {lease.occurrence_id} "
        f"attempt {lease.attempt}{detail} ({WITHHELD}; schedule-status shows the stage "
        "and snapshot_id to reproduce it with ml-delivery run)"
    )


def safe_text(error: BaseException) -> str:
    """An error as text that cannot quote data: its message only when it is safe by contract."""
    if isinstance(error, SafeValueError | ScheduledJobError):
        return f"{exception_type(error)}: {error}"[:2048]
    return withheld_error(error)


class SchedulerStatus(TypedDict):
    """What :meth:`Scheduler.status` reports: the daemon switch, its journal rows and notices.

    ``daemon_enabled`` is the desired state of the ``schedule-start`` loop
    (``schedule-stop`` clears it); it is not a schedule's own ``enabled``
    flag and not proof that a daemon process is alive. ``enabled`` is the
    same value under its earlier name, kept so existing readers still work.
    """

    daemon_enabled: bool
    enabled: bool
    schedules: list[dict[str, object]]
    occurrences: list[dict[str, object]]
    attempts: list[dict[str, object]]
    notices: dict[str, object]


@dataclass(frozen=True, repr=False)
class PlannedOccurrence:
    """One candidate at its observed attempt count. The journal owns its definition."""

    occurrence_id: str
    schedule_id: str
    due: datetime
    attempts: int
    config_digest: str


@dataclass(frozen=True, repr=False)
class SchedulePlan:
    """An in-memory selection scoped to a local workspace, without leases or job config."""

    workspace: Path
    at: datetime
    schedule_id: str | None
    items: tuple[PlannedOccurrence, ...]


class Scheduler:
    """Run due schedule occurrences as leased, backed-off, gated jobs with durable notices."""

    def __init__(
        self,
        workspace: Path,
        *,
        clock: Callable[[], datetime] | None = None,
        notifier: RetrainingNotifier | None = None,
        rng: random.Random | None = None,
        worker_id: str | None = None,
        notify_timeout: float = DEFAULT_NOTIFY_TIMEOUT_SECONDS,
        job_runners: Mapping[str, ScheduledJobRunner] | None = None,
        on_timeout: Callable[[Lease], None] | None = None,
    ) -> None:
        """Open the workspace's control database.

        Args:
            workspace: The automation workspace.
            clock: Wall clock for leases, backoff, runtimes, notices and
                attempt times (aware datetimes). Defaults to the real UTC
                clock. Schedule time is separate: :meth:`tick` takes it as ``at``.
            notifier: Receives every notice. Defaults to
                :class:`~ml_contracts.LogNotifier`.
            rng: Source of backoff jitter; seed it for reproducible delays.
            worker_id: This worker's lease owner name. Defaults to
                ``host:pid:random``, unique per instance.
            notify_timeout: Seconds one delivery may take before it is
                abandoned and retried later.
            job_runners: Runners for :class:`JobScheduleSpec` jobs, by kind.
                Defaults to the installed entry points.
            on_timeout: Called (from the heartbeat thread) after an attempt
                that ran past ``max_runtime_seconds`` was recorded as
                ``timeout`` and notified. The daemon passes a hook that exits
                the process, so a hung job frees the workspace job lock.
        """
        self.workspace = workspace
        self.journal = RunJournal(workspace / "control.sqlite")
        self._clock = clock or _utc_now
        self.notifier: RetrainingNotifier = notifier or LogNotifier()
        self._rng = rng or random.Random()
        self.worker_id = worker_id or f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
        self.notify_timeout = notify_timeout
        self._conflicting_runners: set[str] = set()
        self._job_runners = dict(job_runners) if job_runners is not None else None
        self._on_timeout = on_timeout
        self._active: Lease | None = None
        self._lost = threading.Event()
        self._timed_out = threading.Event()
        self._queued: list[str] = []
        self._warned_baselines: set[str] = set()

    def _now(self) -> datetime:
        """The injected wall clock, checked to be timezone-aware, in UTC."""
        value = self._clock()
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("scheduler clock must return timezone-aware datetimes")
        return value.astimezone(UTC)

    def job_runners(self) -> dict[str, ScheduledJobRunner]:
        """The runners for job schedules: those given, or the installed entry points."""
        if self._job_runners is None:
            self._job_runners, self._conflicting_runners = _runner_inventory()
        return self._job_runners

    def register(self, spec: Schedule, *, replace: bool = False) -> None:
        """Add a schedule, or replace one explicitly; an identical spec is a no-op.

        Replacing a retrain's source keeps the label count of its last
        completed retrain: new labels are counted by primary key against the
        snapshot it last trained on, so a replacement snapshot that repeats
        old rows does not pass ``min_samples``.

        Raises:
            ValueError: the snapshot schema does not match the model, or a
                different spec exists under the id and ``replace`` is false.
        """
        spec = load_schedule(spec.model_dump_json())
        with coordinator_lock(self.workspace / "scheduler"), coordinator_lock(self.workspace):
            if isinstance(spec, ScheduleSpec):
                manifest, _ = SnapshotStore(self.workspace / "snapshots").load(spec.source_snapshot)
                if manifest.spec.digest() != spec.model.dataset.digest():
                    raise ValueError("scheduled source schema does not match model")
            with self.journal._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                previous = conn.execute(
                    "SELECT config_digest FROM schedules WHERE schedule_id=?", [spec.schedule_id]
                ).fetchone()
                if previous and previous[0] == spec.digest():
                    return
                if previous and not replace:
                    raise ValueError(
                        "schedule already exists with different configuration; replace explicitly"
                    )
                # An exhausted occurrence keeps its final failure in status.
                conn.execute(
                    (
                        "UPDATE occurrences SET state='coalesced',error='schedule "
                        "replaced' WHERE schedule_id=? AND (state='pending' OR (state='failed' "
                        "AND COALESCE(code,'')!='attempts_exhausted'))"
                    ),
                    [spec.schedule_id],
                )
                conn.execute(
                    (
                        "INSERT INTO schedules (schedule_id,model_id,config,config_digest,"
                        "enabled,next_due,last_input) VALUES (?,?,?,?,1,?,NULL) ON "
                        "CONFLICT(schedule_id) DO UPDATE SET "
                        "model_id=excluded.model_id,config=excluded.config,config_digest="
                        "excluded.config_digest,enabled=1,next_due=excluded.next_due,last"
                        "_input=NULL"
                    ),
                    [
                        spec.schedule_id,
                        schedule_owner(spec),
                        spec.model_dump_json(),
                        spec.digest(),
                        first_due(spec).isoformat(),
                    ],
                )

    def enable(self, schedule_id: str, enabled: bool) -> None:
        """Pause or resume one schedule.

        Raises:
            ValueError: no schedule has this id.
        """
        with self.journal._connect() as conn:
            if (
                conn.execute(
                    "UPDATE schedules SET enabled=? WHERE schedule_id=?",
                    [int(enabled), schedule_id],
                ).rowcount
                != 1
            ):
                raise ValueError("unknown schedule")

    def running(self, enabled: bool | None = None) -> bool:
        """The desired foreground-loop state, set first when ``enabled`` is given.

        Every write bumps the switch's version (see :meth:`claim_running`).
        """
        with self.journal._connect() as conn:
            if enabled is not None:
                conn.execute(
                    "UPDATE scheduler_state SET enabled=?,switch_version=switch_version+1 "
                    "WHERE singleton=1",
                    [int(enabled)],
                )
            return bool(
                conn.execute("SELECT enabled FROM scheduler_state WHERE singleton=1").fetchone()[0]
            )

    def switch(self) -> tuple[bool, int]:
        """The daemon switch and its version, read together."""
        with self.journal._connect() as conn:
            enabled, version = conn.execute(
                "SELECT enabled,switch_version FROM scheduler_state WHERE singleton=1"
            ).fetchone()
        return bool(enabled), int(version)

    def claim_running(self, version: int) -> bool:
        """Turn the daemon switch on only if it is still at ``version``; whether it was.

        A starting daemon reads the switch once (:meth:`switch`), and claims it
        with this compare-and-set however long the database keeps it waiting:
        a ``schedule-stop`` in between bumps the version, so the claim fails
        and the stop is honoured.
        """
        with self.journal._connect() as conn:
            claimed: int = conn.execute(
                "UPDATE scheduler_state SET enabled=1,switch_version=switch_version+1 "
                "WHERE singleton=1 AND switch_version=?",
                [version],
            ).rowcount
        return claimed == 1

    def status(self) -> SchedulerStatus:
        """Every schedule, occurrence and attempt, with leases, backoff, codes and notices."""
        with self.journal._connect() as conn:
            schedules = [
                {
                    "schedule_id": r[0],
                    "model_id": r[1],
                    "enabled": bool(r[2]),
                    "next_due": r[3],
                    "last_labelled_rows": json.loads(r[4])["rows"] if r[4] else None,
                }
                for r in conn.execute(
                    "SELECT schedule_id,model_id,enabled,next_due,last_labelled FROM schedules "
                    "ORDER BY schedule_id"
                )
            ]
            occurrence_fields = (
                "occurrence_id",
                "schedule_id",
                "due_at",
                "observed_at",
                "state",
                "missed",
                "coalesced_into",
                "attempts",
                "stage",
                "snapshot_id",
                "error",
                "code",
                "next_attempt_at",
                "lease_owner",
                "lease_expires_at",
                "lease_generation",
                "reason",
            )
            occurrences: list[dict[str, object]] = [
                dict(zip(occurrence_fields, r, strict=True))
                for r in conn.execute(
                    "SELECT occurrence_id,schedule_id,due_at,observed_at,state,missed"
                    ",coalesced_into,attempts,stage,snapshot_id,error,code,next_attempt_at,"
                    "lease_owner,lease_expires_at,lease_generation,"
                    "json_extract(result,'$.reason') FROM occurrences "
                    "ORDER BY due_at,occurrence_id"
                )
            ]
            for occurrence in occurrences:
                occurrence["missed"] = bool(occurrence["missed"])
            attempt_fields = (
                "occurrence_id",
                "attempt",
                "started_at",
                "finished_at",
                "state",
                "error",
                "worker",
                "code",
            )
            attempts = [
                dict(zip(attempt_fields, r, strict=True))
                for r in conn.execute(
                    "SELECT occurrence_id,attempt,started_at,finished_at,state,error,worker,code "
                    "FROM occurrence_attempts ORDER BY occurrence_id,attempt"
                )
            ]
            counts = dict(
                conn.execute("SELECT state,count(*) FROM notices GROUP BY state").fetchall()
            )
            undelivered_fields = (
                "notice_id",
                "state",
                "attempts",
                "next_attempt_at",
                "last_error",
                "created_at",
                "notice",
            )
            undelivered = [
                dict(zip(undelivered_fields, (*r[:6], json.loads(r[6])), strict=True))
                for r in conn.execute(
                    "SELECT notice_id,state,attempts,next_attempt_at,last_error,created_at,"
                    "payload FROM notices WHERE state!='sent' ORDER BY created_at,notice_id "
                    "LIMIT 200"
                )
            ]
            daemon = self.running()
            return {
                "daemon_enabled": daemon,
                "enabled": daemon,
                "schedules": schedules,
                "occurrences": occurrences,
                "attempts": attempts,
                "notices": {
                    "pending": int(counts.get("pending", 0)),
                    "sent": int(counts.get("sent", 0)),
                    "dead": int(counts.get("dead", 0)),
                    "undelivered": undelivered,
                },
            }

    # -- durable notices -------------------------------------------------

    def _record_notice(
        self,
        conn: sqlite3.Connection,
        notice: RetrainingNotice,
        notice_id: str | None = None,
        *,
        queue: bool = True,
        batch: list[str] | None = None,
    ) -> str:
        """Store ``notice`` as pending in the caller's transaction; queue it for sending.

        A fixed ``notice_id`` makes the write idempotent: a notice already
        stored under it (sent or not) is not stored again. ``queue=False``
        leaves it for the caller (or the next delivery pass) to send.
        """
        key = notice_id or f"ntc-{uuid.uuid4().hex}"
        stored = notice.model_copy(update={"notice_id": key})
        inserted = conn.execute(
            "INSERT OR IGNORE INTO notices (notice_id,created_at,payload,state) "
            "VALUES (?,?,?,'pending')",
            [key, _stamp(self._now()), stored.model_dump_json()],
        ).rowcount
        if inserted and queue:
            (self._queued if batch is None else batch).append(key)
        return key

    def _publish(self, notice: RetrainingNotice, notice_id: str | None = None) -> str | None:
        """Store ``notice`` in its own transaction and send it; the delivery error, if any."""
        with self.journal._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            key = self._record_notice(conn, notice, notice_id)
        return self._send_queued().get(key)

    def _send_queued(self) -> dict[str, str]:
        """Send the notices this worker just committed; their delivery errors by id."""
        queued, self._queued = self._queued, []
        errors: dict[str, str] = {}
        for key in queued:
            error = self._send(key)
            if error is not None:
                errors[key] = error
        return errors

    def _send(self, notice_id: str) -> str | None:
        """Return only a failure recorded by the current sender.

        A skipped or superseded delivery says nothing about acknowledgement.
        """
        if not self.notify_timeout > 0:
            raise ValueError("notification timeout must be positive")
        claim = timedelta(seconds=self.notify_timeout + 30)
        with self.journal._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now = self._now()
            # The earlier scan may predate another sender's failure and backoff.
            row = conn.execute(
                "SELECT payload,attempts FROM notices WHERE notice_id=? AND state='pending' "
                "AND (next_attempt_at IS NULL OR next_attempt_at<=?) "
                "AND (claimed_until IS NULL OR claimed_until<=?)",
                [notice_id, _stamp(now), _stamp(now)],
            ).fetchone()
            if row is None:
                return None
            deadline = _stamp(now + claim)
            conn.execute(
                "UPDATE notices SET claimed_until=? WHERE notice_id=?", [deadline, notice_id]
            )
        payload, attempts = row
        notice = RetrainingNotice.model_validate_json(payload)
        error = deliver(self.notifier, notice, timeout=self.notify_timeout)
        number = int(attempts) + 1
        dead = error is not None and number >= MAX_NOTICE_ATTEMPTS
        with self.journal._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            settled = self._now()
            retry = None
            if error is not None and not dead:
                delay = min(
                    NOTICE_RETRY_MAX_SECONDS,
                    NOTICE_RETRY_INITIAL_SECONDS * 2.0 ** min(number - 1, 32),
                )
                retry = _stamp(settled + timedelta(seconds=delay))
            # Reclaiming an abandoned send strictly advances its deadline.
            # A settled retry increments attempts, even if the clock later moves back.
            recorded = conn.execute(
                "UPDATE notices SET state=?,attempts=?,last_error=?,claimed_until=NULL,"
                "next_attempt_at=?,sent_at=? WHERE notice_id=? AND state='pending' "
                "AND attempts=? AND claimed_until=?",
                [
                    "sent" if error is None else "dead" if dead else "pending",
                    number,
                    error,
                    retry,
                    _stamp(settled) if error is None else None,
                    notice_id,
                    attempts,
                    deadline,
                ],
            ).rowcount
            if recorded != 1:
                return None
        if dead:
            logger.error(
                "notice %s for job %s was not delivered after %d attempts; it is kept as dead "
                "in control.sqlite (schedule-status shows it)",
                notice_id,
                notice.job_id,
                number,
            )
        return error

    def deliver_notices(self, limit: int = NOTICE_BATCH) -> dict[str, str]:
        """Send up to ``limit`` pending notices that are due; their delivery errors by id.

        Called at the start of every tick (and by the daemon while the job lock
        is busy), so a notice that failed earlier is retried with backoff
        until it is delivered or kept as ``dead`` after
        :data:`MAX_NOTICE_ATTEMPTS`.
        """
        now = _stamp(self._now())
        with self.journal._connect() as conn:
            due = [
                row[0]
                for row in conn.execute(
                    "SELECT notice_id FROM notices WHERE state='pending' AND "
                    "(next_attempt_at IS NULL OR next_attempt_at<=?) AND "
                    "(claimed_until IS NULL OR claimed_until<=?) ORDER BY created_at,notice_id "
                    "LIMIT ?",
                    [now, now, limit],
                )
            ]
        errors: dict[str, str] = {}
        for key in due:
            error = self._send(key)
            if error is not None:
                # The receiver is likely down: stop, rather than wait out the
                # timeout once per queued notice. The rest wait for the next pass.
                errors[key] = error
                break
        return errors

    def notify(self, notice: RetrainingNotice, notice_id: str | None = None) -> str | None:
        """Store ``notice`` durably and send it; the delivery error, if any (kept for retry).

        For notices about the scheduler itself (the daemon's ``tick_failed``
        and ``scheduler_stopped``). A fixed ``notice_id`` stores it once.
        """
        return self._publish(notice, notice_id)

    # -- planning ----------------------------------------------------------

    def _sweep_lapsed(self, conn: sqlite3.Connection, now: datetime, batch: list[str]) -> None:
        """Fail every running occurrence whose lease has lapsed, with backoff, and record notices.

        A row with no lease (written before leases existed) counts as lapsed.
        The caller holds a write transaction on ``conn``. A crashed worker's
        job waits ``backoff_seconds`` before it is claimed again, so a crash
        loop (out of memory, say) does not spend every attempt at once.
        """
        rows = conn.execute(
            "SELECT o.occurrence_id,o.schedule_id,o.config,o.attempts,o.lease_owner,"
            "o.lease_expires_at,o.config!=s.config FROM occurrences o "
            "LEFT JOIN schedules s USING(schedule_id) WHERE o.state='running'"
        ).fetchall()
        for key, schedule_id, config, attempts, owner, expires, replaced in rows:
            if expires is not None and datetime.fromisoformat(expires) > now:
                continue
            try:
                retraining = load_schedule(config).retraining
            except Exception as error:  # a stored config that no longer loads cannot retry
                logger.error("occurrence %s does not load: %s", key, safe_text(error))
                retraining = RetrainingConfig(max_attempts=max(1, min(10, attempts)))
            exhausted = attempts >= retraining.max_attempts
            code: RetrainingCode = "attempts_exhausted" if exhausted else "lease_expired"
            # Replacement cannot coalesce a running job until its lease expires.
            retired = replaced and not exhausted
            retry_at = (
                None
                if exhausted or retired
                else now
                + timedelta(
                    seconds=retraining.backoff_seconds(max(1, attempts), self._rng.random())
                )
            )
            conn.execute(
                "UPDATE occurrence_attempts SET state='failed',finished_at=?,error=?,"
                "code='lease_expired' WHERE occurrence_id=? AND attempt=? AND state='running'",
                [_stamp(now), ABANDONED, key, attempts],
            )
            conn.execute(
                "UPDATE occurrences SET state=?,error=?,code=?,lease_owner=NULL,"
                "lease_expires_at=NULL,next_attempt_at=? WHERE occurrence_id=? "
                "AND state='running' AND attempts=?",
                [
                    "coalesced" if retired else "failed",
                    "schedule replaced" if retired else ABANDONED,
                    code,
                    None if retry_at is None else _stamp(retry_at),
                    key,
                    attempts,
                ],
            )
            self._record_notice(
                conn,
                RetrainingNotice(
                    event="failed",
                    code=code,
                    job_id=schedule_id,
                    run_id=key,
                    attempt=attempts,
                    final=retry_at is None,
                    next_attempt_at=retry_at,
                    message=(
                        f"worker {owner or 'unknown'} stopped renewing its lease; "
                        + (
                            "schedule replaced"
                            if retired
                            else "no attempts left"
                            if exhausted
                            else "another worker may take over"
                        )
                    ),
                ),
                batch=batch,
            )

    def _plan(self, at: datetime, selected_id: str | None = None) -> list[str]:
        """Record each occurrence due by ``at``, coalescing missed ones; sweep lapsed leases.

        Each schedule plans inside its own savepoint: one whose stored config
        no longer loads, or whose catch-up is too long, is rolled back,
        recorded with a ``schedule_invalid`` notice (once per config and
        error) and skipped, and the other schedules still plan.
        """
        now = self._now()
        wall = _stamp(now)
        batch: list[str] = []
        with self.journal._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._sweep_lapsed(conn, now, batch)
            for schedule_id, config, config_digest, next_text in conn.execute(
                (
                    "SELECT schedule_id,config,config_digest,next_due FROM schedules "
                    "WHERE enabled=1 AND (? IS NULL OR schedule_id=?)"
                ),
                [selected_id, selected_id],
            ).fetchall():
                conn.execute("SAVEPOINT plan_schedule")
                try:
                    self._plan_one(conn, schedule_id, config, next_text, at, wall)
                except sqlite3.Error:
                    raise
                except Exception as error:  # one bad schedule must not stop the others
                    conn.execute("ROLLBACK TO plan_schedule")
                    text = safe_text(error)
                    logger.error("schedule %s could not be planned: %s", schedule_id, text)
                    self._record_notice(
                        conn,
                        RetrainingNotice(
                            event="failed",
                            code="schedule_invalid",
                            job_id=schedule_id,
                            message=(
                                f"schedule {schedule_id} could not be planned and was skipped: "
                                f"{text}; fix it and replace it with schedule-add --replace"
                            ),
                        ),
                        batch=batch,
                        notice_id="ntc-invalid-"
                        + canonical_digest(
                            {"schedule": schedule_id, "config": config_digest, "error": text}
                        )[:32],
                    )
                conn.execute("RELEASE plan_schedule")
        return batch

    def _plan_one(
        self,
        conn: sqlite3.Connection,
        schedule_id: str,
        config: str,
        next_text: str,
        at: datetime,
        wall: str,
    ) -> None:
        """Record the occurrences of one schedule due by ``at`` (see :meth:`_plan`).

        Raises:
            ValueError: the stored config does not load, or the catch-up passes
                ``max_catch_up_occurrences``.
        """
        spec = load_schedule(config)
        limit = spec.retraining.max_catch_up_occurrences
        due = datetime.fromisoformat(next_text)
        dues = []
        while due <= at:
            dues.append(due)
            if len(dues) > limit:
                raise SafeValueError(
                    f"catch-up exceeds {limit} daily occurrences "
                    "(retraining.max_catch_up_occurrences); narrow the schedule start"
                )
            due = next_due(due, spec)
        if not dues:
            return
        latest = occurrence_id(spec, dues[-1])
        # An exhausted occurrence keeps its final failure: it is never coalesced.
        conn.execute(
            (
                "UPDATE occurrences SET state='coalesced',coalesced_into=? WHERE "
                "schedule_id=? AND (state='pending' OR (state='failed' AND "
                "COALESCE(code,'')!='attempts_exhausted')) AND due_at<?"
            ),
            [latest, schedule_id, dues[-1].isoformat()],
        )
        for instant in dues:
            key = occurrence_id(spec, instant)
            state = "pending" if key == latest else "coalesced"
            conn.execute(
                (
                    "INSERT OR IGNORE INTO occurrences "
                    "(occurrence_id,schedule_id,config,due_at,observed_at,state,misse"
                    "d,coalesced_into) VALUES (?,?,?,?,?,?,?,?)"
                ),
                [
                    key,
                    schedule_id,
                    config,
                    instant.isoformat(),
                    wall,
                    state,
                    int(instant < at),
                    None if key == latest else latest,
                ],
            )
        conn.execute(
            "UPDATE schedules SET next_due=? WHERE schedule_id=?",
            [due.isoformat(), schedule_id],
        )

    # -- leases --------------------------------------------------------------

    def _claim(self, item: PlannedOccurrence, plan: SchedulePlan) -> tuple[Lease, Schedule] | None:
        """Recheck authority, definition and retry eligibility before spending a generation."""
        key = item.occurrence_id
        with self.journal._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT o.schedule_id,o.state,o.attempts,o.next_attempt_at,o.config "
                "FROM occurrences o JOIN schedules s USING(schedule_id) "
                "WHERE o.occurrence_id=? AND o.schedule_id=? AND o.attempts=? "
                "AND o.due_at=? AND o.due_at<=? AND (? IS NULL OR o.schedule_id=?) "
                "AND s.enabled=1 AND s.config_digest=? AND o.config=s.config",
                [
                    key,
                    item.schedule_id,
                    item.attempts,
                    _stamp(item.due),
                    _stamp(plan.at),
                    plan.schedule_id,
                    plan.schedule_id,
                    item.config_digest,
                ],
            ).fetchone()
            if row is None:
                return None
            schedule_id, state, attempts, next_attempt, config = row
            try:
                spec = load_schedule(config)
            except Exception as error:
                logger.error("occurrence %s does not load: %s", key, safe_text(error))
                return None
            if spec.schedule_id != schedule_id:
                raise ValueError("stored schedule identity mismatch")
            now = self._now()
            seconds = spec.retraining.lease_seconds
            if state not in ("pending", "failed") or attempts >= spec.retraining.max_attempts:
                return None
            if next_attempt is not None and datetime.fromisoformat(next_attempt) > now:
                return None
            number = attempts + 1
            generation = next_lease_generation(conn)
            claimed = conn.execute(
                "UPDATE occurrences SET state='running',attempts=?,error=NULL,code=NULL,"
                "next_attempt_at=NULL,lease_owner=?,lease_expires_at=?,lease_generation=? "
                "WHERE occurrence_id=? AND attempts=? AND state IN ('pending','failed')",
                [
                    number,
                    self.worker_id,
                    _stamp(now + timedelta(seconds=seconds)),
                    generation,
                    key,
                    attempts,
                ],
            ).rowcount
            if claimed != 1:
                # The with-block commits on return; undo the drawn generation's
                # increment too, so a lost race leaves the database unchanged.
                conn.rollback()
                return None
            conn.execute(
                "INSERT INTO occurrence_attempts (occurrence_id,attempt,started_at,state,worker) "
                "VALUES (?,?,?,'running',?)",
                [key, number, _stamp(now), self.worker_id],
            )
        return Lease(key, schedule_id, number, self.worker_id, seconds, generation, now), spec

    def _renew(self, lease: Lease) -> bool:
        """Extend ``lease`` by its length from now; false when it is no longer this worker's."""
        expires = _stamp(self._now() + timedelta(seconds=lease.seconds))
        with self.journal._connect() as conn:
            renewed: int = conn.execute(
                "UPDATE occurrences SET lease_expires_at=? WHERE occurrence_id=? "
                "AND lease_generation=? AND state='running'",
                [expires, lease.occurrence_id, lease.generation],
            ).rowcount
        return renewed == 1

    @contextmanager
    def _holding(self, lease: Lease, spec: Schedule | None = None) -> Iterator[None]:
        """Renew ``lease`` from a heartbeat thread every third of its length while a job runs.

        The heartbeat waits on real time (a :class:`threading.Event`), not on
        the injected clock, and is stopped and joined when the job ends. With
        ``spec``, it is also the watchdog: once the attempt has run
        ``max_runtime_seconds`` on the scheduler's clock, it records the
        attempt as ``timeout`` (see :meth:`_time_out`) and stops renewing.
        """
        stop = threading.Event()
        self._lost.clear()
        self._timed_out.clear()
        self._active = lease
        started = lease.claimed_at or self._now()
        deadline = (
            None
            if spec is None
            else started + timedelta(seconds=spec.retraining.max_runtime_seconds)
        )

        def beat() -> None:
            """Renew until stopped; time the attempt out; flag a lost lease."""
            while not stop.wait(lease.seconds / 3):
                try:
                    if deadline is not None and spec is not None and self._now() >= deadline:
                        self._time_out_bounded(lease, spec, stop)
                        return
                    if not self._renew(lease):
                        self._lost.set()
                        return
                except sqlite3.Error as error:  # the next checkpoint re-checks the lease
                    logger.warning("lease renewal for %s failed: %s", lease.occurrence_id, error)

        thread = threading.Thread(
            target=beat, name=f"lease-heartbeat-{lease.occurrence_id}", daemon=True
        )
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()
            self._active = None

    def _time_out_bounded(self, lease: Lease, spec: Schedule, stop: threading.Event) -> None:
        """Record a timeout in a bounded number of tries, then end the attempt regardless.

        A hung job can hold a write transaction, or the control database can
        be unwritable; recording the timeout then raises. After
        :data:`TIMEOUT_RECORD_TRIES` tries (each waiting at most
        :data:`TIMEOUT_RECORD_BUSY_SECONDS` for a lock) the notice is
        delivered straight to the notifier, the attempt is treated as timed
        out, and the ``on_timeout`` hook runs, so the daemon still exits 75.
        The next worker sweeps the unrecorded attempt when its lease lapses.
        """
        for attempt in range(1, TIMEOUT_RECORD_TRIES + 1):
            try:
                self._time_out(lease, spec, busy_seconds=TIMEOUT_RECORD_BUSY_SECONDS)
                return
            except sqlite3.Error as error:
                logger.error(
                    "timeout of %s not recorded (try %d of %d): %s",
                    lease.occurrence_id,
                    attempt,
                    TIMEOUT_RECORD_TRIES,
                    safe_text(error),
                )
                if attempt < TIMEOUT_RECORD_TRIES and stop.wait(TIMEOUT_RECORD_PAUSE_SECONDS):
                    return  # the job ended meanwhile: nothing hangs any more
        limit = spec.retraining.max_runtime_seconds
        message = (
            f"attempt {lease.attempt} of occurrence {lease.occurrence_id} ran past "
            f"max_runtime_seconds={limit}; the control database did not accept the timeout, "
            "so the worker is ending the attempt and its lease lapses for the next worker"
        )
        self._timed_out.set()
        self._lost.set()
        logger.error("%s", message)
        try:
            notice = RetrainingNotice(
                event="failed",
                code="timeout",
                job_id=lease.schedule_id,
                run_id=lease.occurrence_id,
                attempt=lease.attempt,
                final=False,
                message=message,
                metrics={"max_runtime_seconds": float(limit)},
            )
            undelivered = deliver(self.notifier, notice, timeout=self.notify_timeout)
            if undelivered is not None:
                logger.error("timeout notice was not delivered: %s", undelivered)
        finally:
            if self._on_timeout is not None:
                self._on_timeout(lease)

    def _time_out(self, lease: Lease, spec: Schedule, *, busy_seconds: float = 10) -> None:
        """Fail an attempt that ran past ``max_runtime_seconds``, release its lease and notify.

        Fenced on the lease generation, like every write under a lease: after
        it the occurrence is no longer running under this generation, so the
        hung job's later checkpoints, result and activation are all refused.
        The attempt retries after a backoff (or is exhausted). Then the
        ``on_timeout`` hook runs.

        Raises:
            sqlite3.Error: the timeout could not be recorded (a lock held past
                ``busy_seconds``, an unwritable database); nothing ran yet.
        """
        now = self._now()
        limit = spec.retraining.max_runtime_seconds
        exhausted = lease.attempt >= spec.retraining.max_attempts
        retry_at = (
            None
            if exhausted
            else now
            + timedelta(seconds=spec.retraining.backoff_seconds(lease.attempt, self._rng.random()))
        )
        code: RetrainingCode = "attempts_exhausted" if exhausted else "timeout"
        message = (
            f"attempt {lease.attempt} of occurrence {lease.occurrence_id} ran past "
            f"max_runtime_seconds={limit}; its lease is released"
        )
        with self.journal._connect(timeout=busy_seconds) as conn:
            conn.execute("BEGIN IMMEDIATE")
            owned = conn.execute(
                "UPDATE occurrences SET state='failed',error=?,code=?,next_attempt_at=?,"
                "lease_owner=NULL,lease_expires_at=NULL WHERE occurrence_id=? "
                "AND lease_generation=? AND state='running'",
                [
                    message,
                    code,
                    None if retry_at is None else _stamp(retry_at),
                    lease.occurrence_id,
                    lease.generation,
                ],
            ).rowcount
            if owned != 1:
                self._lost.set()
                return
            conn.execute(
                "UPDATE occurrence_attempts SET state='failed',finished_at=?,error=?,"
                "code='timeout' WHERE occurrence_id=? AND attempt=? AND state='running'",
                [_stamp(now), message, lease.occurrence_id, lease.attempt],
            )
            # Sent below from this (heartbeat) thread, not through the main
            # thread's queue, which the job may still be using.
            key = self._record_notice(
                conn,
                RetrainingNotice(
                    event="failed",
                    code=code,
                    job_id=lease.schedule_id,
                    run_id=lease.occurrence_id,
                    attempt=lease.attempt,
                    final=exhausted,
                    next_attempt_at=retry_at,
                    message=message,
                    metrics={"max_runtime_seconds": float(limit)},
                ),
                queue=False,
            )
        self._timed_out.set()
        self._lost.set()
        logger.error("%s", message)
        try:
            self._send(key)
        except Exception as error:  # the notice is stored; the next tick sends it
            logger.error("timeout notice %s was not sent: %s", key, safe_text(error))
        finally:
            # The timeout is committed: the hook runs whatever delivery did, or
            # the hung process would keep the workspace job lock.
            if self._on_timeout is not None:
                self._on_timeout(lease)

    def _fence(self, key: str) -> LeaseFence | None:
        """The fencing token of the lease this worker holds on ``key``, if it holds one."""
        lease = self._active
        return lease.fence if lease is not None and lease.occurrence_id == key else None

    def checkpoint(self, key: str, stage: str, snapshot_id: str | None = None) -> None:
        """Record that occurrence ``key`` reached ``stage``, after checking this worker's lease.

        Raises:
            LeaseLostError: another worker has taken the job over, or it timed
                out; stop before writing anything more (in particular, before
                activation).
        """
        lease = self._active
        if lease is None or lease.occurrence_id != key:
            raise LeaseLostError("no active lease for this occurrence")
        self._checkpoint(lease, stage, snapshot_id)

    def _checkpoint(self, lease: Lease, stage: str, snapshot_id: str | None = None) -> None:
        """A retained callback must never borrow the generation of a later attempt."""
        key = lease.occurrence_id
        if self._active is not lease or self._lost.is_set() or not self._renew(lease):
            raise LeaseLostError(
                f"lease on {key} (attempt {lease.attempt}) was taken over by another worker"
                if not self._timed_out.is_set()
                else f"attempt {lease.attempt} of {key} timed out; its lease was released"
            )
        # A takeover can also occur between the renewal and this update.
        with self.journal._connect() as conn:
            written = conn.execute(
                "UPDATE occurrences SET stage=?,snapshot_id=COALESCE(?,snapshot_id) "
                "WHERE occurrence_id=? AND lease_generation=? AND state='running'",
                [stage, snapshot_id, key, lease.generation],
            ).rowcount
            if written != 1:
                raise LeaseLostError(
                    f"lease on {key} (attempt {lease.attempt}) was taken over by another worker"
                )

    # -- recording -----------------------------------------------------------

    def _finish(self, lease: Lease, spec: Schedule, outcome: dict[str, object]) -> bool:
        """Record a finished attempt and its notice; false if the lease is lost.

        The notice is stored in the same transaction as the result, and sent
        after commit.
        """
        state = str(outcome["state"])
        code = outcome.get("code")
        # An alert's safe message stays in status, on the occurrence and attempt.
        error = outcome.get("error") if state == "alert" else None
        finished = _stamp(self._now())
        with self.journal._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            owned = conn.execute(
                "UPDATE occurrences SET state=?,stage='complete',result=?,error=?,code=?,"
                "lease_owner=NULL,lease_expires_at=NULL WHERE occurrence_id=? "
                "AND lease_generation=? AND state='running'",
                [state, json.dumps(outcome), error, code, lease.occurrence_id, lease.generation],
            ).rowcount
            if owned != 1:
                conn.execute(
                    "UPDATE occurrence_attempts SET state='failed',finished_at=?,error=?,"
                    "code='lease_lost' WHERE occurrence_id=? AND attempt=? AND state='running'",
                    [
                        finished,
                        "lease lost before the result was recorded",
                        lease.occurrence_id,
                        lease.attempt,
                    ],
                )
                return False
            conn.execute(
                "UPDATE occurrence_attempts SET state=?,finished_at=?,code=?,error=? WHERE "
                "occurrence_id=? AND attempt=?",
                [state, finished, code, error, lease.occurrence_id, lease.attempt],
            )
            if state == "succeeded" and isinstance(spec, ScheduleSpec):
                labelled = outcome.get("labelled_rows")
                stored = (
                    None
                    if labelled is None
                    else json.dumps(
                        {
                            "dataset": spec.model.dataset.digest(),
                            "rows": labelled,
                            "snapshot": outcome.get("snapshot_id"),
                        }
                    )
                )
                conn.execute(
                    "UPDATE schedules SET last_input=?,last_labelled=COALESCE(?,last_labelled) "
                    "WHERE schedule_id=?",
                    [outcome["input_fingerprint"], stored, spec.schedule_id],
                )
            notice = self._outcome_notice(lease, spec, outcome)
            if notice is not None:
                self._record_notice(conn, notice)
        return True

    def _fail(
        self, lease: Lease, spec: Schedule, message: str, code: RetrainingCode
    ) -> dict[str, object]:
        """Record a failed attempt, its backoff and notice; send it; return the outcome."""
        now = self._now()
        exhausted = lease.attempt >= spec.retraining.max_attempts
        retry_at = (
            None
            if exhausted
            else now
            + timedelta(seconds=spec.retraining.backoff_seconds(lease.attempt, self._rng.random()))
        )
        recorded: RetrainingCode = "attempts_exhausted" if exhausted else code
        with self.journal._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            owned = (
                conn.execute(
                    "UPDATE occurrences SET state='failed',error=?,code=?,next_attempt_at=?,"
                    "lease_owner=NULL,lease_expires_at=NULL WHERE occurrence_id=? "
                    "AND lease_generation=? AND state='running'",
                    [
                        message,
                        recorded,
                        None if retry_at is None else _stamp(retry_at),
                        lease.occurrence_id,
                        lease.generation,
                    ],
                ).rowcount
                == 1
            )
            if not owned:
                # Another worker owns the job now; this worker reports and stops.
                code, recorded, retry_at, exhausted = "lease_lost", "lease_lost", None, True
            conn.execute(
                "UPDATE occurrence_attempts SET state='failed',finished_at=?,error=?,code=? "
                "WHERE occurrence_id=? AND attempt=? AND state='running'",
                [_stamp(now), message, code, lease.occurrence_id, lease.attempt],
            )
            key = self._record_notice(
                conn,
                RetrainingNotice(
                    event="failed",
                    code=recorded,
                    job_id=lease.schedule_id,
                    run_id=lease.occurrence_id,
                    attempt=lease.attempt,
                    final=exhausted,
                    next_attempt_at=retry_at,
                    message=message,
                ),
            )
        return {
            "occurrence_id": lease.occurrence_id,
            "state": "failed" if owned else "lease_lost",
            "code": recorded,
            "error": message,
            "attempt": lease.attempt,
            "next_attempt_at": None if retry_at is None else _stamp(retry_at),
            "notification_error": self._send_queued().get(key),
        }

    # -- jobs ----------------------------------------------------------------

    def _snapshot(self, spec: ScheduleSpec, due: datetime) -> str | None:
        """The snapshot a job trains on: the source, or the replay prefix released by ``due``.

        Replay releases nothing after the scheduler's clock (the injected one),
        so a test clock and the guard agree.
        """
        if spec.mode == "static":
            return spec.source_snapshot
        if due > self._now():
            raise ValueError(
                "historical replay cannot release observations from future wall-clock time"
            )
        with coordinator_lock(self.workspace):
            store = SnapshotStore(self.workspace / "snapshots")
            source, frame = store.load(spec.source_snapshot)
            split = split_dataset(frame, spec.model.dataset)
            time_column = spec.model.dataset.time_column
            assert time_column is not None
            # The full source's final audit block is NEVER released for selection.
            audit_start = split.test[time_column].min()
            released = frame[
                (frame[time_column] <= due) & (frame[time_column] < audit_start)
            ].copy()
            if released.empty:
                return None
            identity = (
                "replay-"
                + canonical_digest(
                    {"source": source.digest(), "due": due.isoformat(), "schedule": spec.digest()}
                )[:32]
            )
            store.freeze(
                FrameSource(released),
                spec.model.dataset,
                identity,
                source_version=source.logical_digest,
                preparation_revision=spec.digest(),
                as_of=due,
            )
            return identity

    @staticmethod
    def _labelled_mask(frame: pd.DataFrame, dataset: DatasetSpec) -> pd.Series:
        """Which rows of ``frame`` are labelled: target present (every row with no target)."""
        if dataset.target is None:
            return pd.Series(True, index=frame.index)
        return frame[dataset.target].notna()

    def _last_trained_snapshot(self, schedule_id: str, last: dict[str, object]) -> str | None:
        """The snapshot the last completed retrain trained on, recovered if its record lacks it.

        A record written before keyed counting has only ``dataset`` and
        ``rows``. The snapshot is then recovered from the journal: the
        ``snapshot_id`` the newest succeeded occurrence of the schedule
        recorded at its ``prepared`` checkpoint.
        """
        recorded = last.get("snapshot")
        if isinstance(recorded, str):
            return recorded
        with self.journal._connect() as conn:
            row = conn.execute(
                "SELECT snapshot_id FROM occurrences WHERE schedule_id=? AND state='succeeded' "
                "AND snapshot_id IS NOT NULL ORDER BY due_at DESC, occurrence_id DESC LIMIT 1",
                [schedule_id],
            ).fetchone()
        return str(row[0]) if row else None

    def _warn_unknown_baseline(self, schedule_id: str, why: str) -> None:
        """Warn, once per schedule and worker, that every labelled row counts as new."""
        if schedule_id in self._warned_baselines:
            return
        self._warned_baselines.add(schedule_id)
        logger.warning(
            "the snapshot of the last retrain of %s %s; every labelled row counts as new for "
            "min_samples (this errs toward retraining once, then the count is keyed again)",
            schedule_id,
            why,
        )

    def _labelled_since_last_retrain(
        self, spec: ScheduleSpec, frame: pd.DataFrame
    ) -> tuple[int, int]:
        """Labelled rows in ``frame``, and how many of them are really new since the last retrain.

        A row is new when it is labelled now and its primary key was not
        labelled in the snapshot the last completed retrain trained on, so a
        replacement snapshot that repeats old rows counts only the rows it
        adds. The record of the last retrain is kept with its dataset digest;
        a different dataset counts every labelled row as new. A record
        without its snapshot (written before keyed counting) recovers it from
        the journal. When it cannot be recovered or read, a difference in row
        counts would be wrong across a source replacement (220 new keys in
        place of 220 old ones would count 0), so every labelled row counts as
        new and a warning says so once.
        """
        dataset = spec.model.dataset
        mask = self._labelled_mask(frame, dataset)
        labelled = int(mask.sum())
        with self.journal._connect() as conn:
            stored = conn.execute(
                "SELECT last_labelled FROM schedules WHERE schedule_id=?", [spec.schedule_id]
            ).fetchone()
        if not stored or not stored[0]:
            return labelled, labelled
        last = json.loads(stored[0])
        if last.get("dataset") != dataset.digest():
            return labelled, labelled
        previous = self._last_trained_snapshot(spec.schedule_id, last)
        if previous is None:
            self._warn_unknown_baseline(spec.schedule_id, "is not recorded")
            return labelled, labelled
        try:
            _, old = SnapshotStore(self.workspace / "snapshots").load(previous)
        except (OSError, ValueError) as error:
            self._warn_unknown_baseline(
                spec.schedule_id, f"({previous}) is unreadable ({exception_type(error)})"
            )
            return labelled, labelled
        keys = list(dataset.primary_key)
        known = old.loc[self._labelled_mask(old, dataset), keys].drop_duplicates()
        current = frame.loc[mask, keys]
        # Key tuples, not a merge indicator: any column name is a valid key.
        seen = pd.MultiIndex.from_frame(known)
        return labelled, int((~pd.MultiIndex.from_frame(current).isin(seen)).sum())

    def _execute(self, key: str, spec: Schedule, due: datetime) -> dict[str, object]:
        """Run one occurrence's job: a retrain, or the job of a job schedule; the outcome."""
        if isinstance(spec, JobScheduleSpec):
            return self._execute_job(key, spec, due)
        return self._execute_retrain(key, spec, due)

    def _execute_job(self, key: str, spec: JobScheduleSpec, due: datetime) -> dict[str, object]:
        """Run a job schedule's job through its registered runner.

        Raises:
            ScheduledJobError: no runner is installed for the job's kind, or the
                runner reported a failure.
        """
        runner = self.job_runners().get(spec.job.kind)
        if spec.job.kind in self._conflicting_runners:
            raise ScheduledJobError(
                f"multiple providers for {spec.job.kind!r} under {JOB_RUNNER_GROUP}. "
                "Keep one registration and restart the scheduler."
            )
        if runner is None:
            raise ScheduledJobError(
                f"no runner is installed for scheduled job kind {spec.job.kind!r} (install the "
                f"package that registers it under {JOB_RUNNER_GROUP})"
            )
        lease = self._active
        if lease is None or lease.occurrence_id != key:
            raise LeaseLostError("no active lease for this occurrence")
        context = ScheduledJobContext(
            workspace=self.workspace,
            schedule_id=spec.schedule_id,
            occurrence_id=key,
            due=due,
            attempt=lease.attempt,
            checkpoint=lambda stage: self._checkpoint(lease, stage),
        )
        self.checkpoint(key, "started")
        summary: dict[str, JsonValue] = runner(spec.job, context)
        self.checkpoint(key, "finished")
        return {
            "state": "succeeded",
            "job": spec.job.kind,
            "input_fingerprint": key,
            "run_id": key,
            "summary": summary,
            "completed_at": _stamp(self._now()),
        }

    def _execute_retrain(self, key: str, spec: ScheduleSpec, due: datetime) -> dict[str, object]:
        """Prepare, gate, train and activate one retrain occurrence; the outcome to record."""
        snapshot_id = self._snapshot(spec, due)
        if snapshot_id is None:
            return {
                "state": "skipped_no_data",
                "code": "no_new_data",
                "reason": "no released observations",
            }
        manifest, frame = SnapshotStore(self.workspace / "snapshots").load(snapshot_id)
        runtime = (
            forecast_runtime_digest()
            if spec.model.algorithm.task == "forecasting"
            else runtime_digest()
        )
        fingerprint = canonical_digest(
            {
                "rows": manifest.logical_digest,
                "model": spec.model.digest(),
                "policy": spec.policy.digest() if spec.policy else None,
                "runtime": runtime,
                "forecast_plan": spec.forecast_plan.digest() if spec.forecast_plan else None,
            }
        )
        with self.journal._connect() as conn:
            last = conn.execute(
                "SELECT last_input FROM schedules WHERE schedule_id=?", [spec.schedule_id]
            ).fetchone()[0]
        # A factory= plug-in's runs are never reused (runner.factory_built): what it
        # builds may change without changing this fingerprint, so it is retrained
        # on every occurrence instead of being skipped for unchanged inputs.
        if last == fingerprint and not factory_built(spec.model):
            return {
                "state": "skipped_no_data",
                "code": "no_new_data",
                "reason": "no new eligible rows/configuration/runtime",
            }
        labelled, new = self._labelled_since_last_retrain(spec, frame)
        if new < spec.retraining.min_samples:
            return {
                "state": "skipped_min_samples",
                "code": "min_samples",
                "reason": (
                    f"{new} new labelled rows since the last completed retrain; "
                    f"min_samples={spec.retraining.min_samples}; the next occurrence runs when "
                    f"{spec.retraining.min_samples} have accumulated, or lower "
                    "retraining.min_samples and re-add with --replace"
                ),
                "labelled_rows": labelled,
                "new_labelled_rows": new,
                "min_samples": spec.retraining.min_samples,
            }
        self.checkpoint(key, "prepared", snapshot_id)
        task = spec.model.algorithm.task
        result: Result
        if task == "classification":
            assert spec.policy is not None
            result = run_experiment(self.workspace, spec.model, spec.policy, snapshot_id, key)
        elif task == "forecasting":
            assert spec.policy is not None and spec.forecast_plan is not None
            result = run_forecast(
                self.workspace, spec.model, spec.policy, snapshot_id, key, spec.forecast_plan
            )
        else:
            result = run_tabular(self.workspace, spec.model, snapshot_id, key, spec.policy)
        # Checks the lease, so a worker whose job was taken over stops here.
        self.checkpoint(key, "trained")
        receipt = None
        if task != "clustering":
            assert spec.policy is not None
            if spec.policy.mode == "automatic" and spec.policy.schema_version == "0.2.0":
                gaps = spec.model.activation_gaps()
                if gaps:
                    raise ActivationBlockedError(". ".join(gaps))
            # The lease can still be lost during the comparison; the activation
            # write is conditional on this generation in its own transaction,
            # so a stale worker's activation raises StaleLeaseError instead.
            try:
                receipt = promote_run(
                    self.workspace, spec.model, spec.policy, key, fence=self._fence(key)
                )
            except TrainingEntityOverlap:
                return {
                    "state": "alert",
                    "code": "job_failed",
                    "error": (
                        "Activation blocked. The active model trained on validation entities. "
                        "Pause the schedule and prepare a fresh split with unseen entities."
                    ),
                }
            except FrozenReferenceMismatch:
                # Retrying this immutable occurrence cannot change its baseline.
                return {
                    "state": "alert",
                    "code": "job_failed",
                    "error": (
                        "Activation blocked. Frozen baseline mismatch. Pause the schedule. "
                        "Before first activation, review the snapshot and use freeze-reference "
                        "on the matching draft run. Otherwise retain the incumbent's baseline. "
                        "Update the model with schedule-add --replace."
                    ),
                }
            outcome = receipt.holdout.decision if receipt.holdout else receipt.decision
            if outcome and outcome.status == "blocked" and outcome.reason != "policy_disabled":
                raise ActivationBlockedError(outcome.reason)
        self.checkpoint(key, "activation_recorded")
        return {
            "state": "succeeded",
            "input_fingerprint": fingerprint,
            "run_id": key,
            "run_result_digest": result.digest(),
            "snapshot_id": snapshot_id,
            "labelled_rows": labelled,
            "new_labelled_rows": new,
            "simulated_due": due.isoformat() if spec.mode == "historical-replay" else None,
            "completed_at": _stamp(self._now()),
            "release": receipt.model_dump(mode="json") if receipt else None,
        }

    def _scope(self, at: datetime | None, schedule_id: str | None) -> datetime:
        """Validate a request before any delivery or durable planning change."""
        at = at or self._now()
        if at.tzinfo is None or at.utcoffset() is None:
            raise ValueError("scheduler time must be timezone-aware")
        if schedule_id is not None:
            with self.journal._connect() as conn:
                if (
                    conn.execute(
                        "SELECT 1 FROM schedules WHERE schedule_id=?", [schedule_id]
                    ).fetchone()
                    is None
                ):
                    raise ValueError("unknown schedule")
        return at.astimezone(UTC)

    def _select(self, at: datetime, schedule_id: str | None) -> SchedulePlan:
        """Capture a stable candidate order. Retry timing is checked at claim time."""
        with self.journal._connect() as conn:
            rows = conn.execute(
                "SELECT o.occurrence_id,o.schedule_id,o.due_at,o.attempts,s.config_digest "
                "FROM occurrences o JOIN schedules s USING(schedule_id) WHERE "
                "s.enabled=1 AND o.config=s.config AND COALESCE(o.code,'')!='attempts_exhausted' "
                "AND o.state IN ('pending','failed') AND o.due_at<=? "
                "AND (? IS NULL OR o.schedule_id=?) ORDER BY o.due_at,o.occurrence_id",
                [_stamp(at), schedule_id, schedule_id],
            ).fetchall()
        items = tuple(
            PlannedOccurrence(key, name, datetime.fromisoformat(due), attempt, digest)
            for key, name, due, attempt, digest in rows
        )
        return SchedulePlan(self.workspace.resolve(), at, schedule_id, items)

    def plan(self, at: datetime | None = None, schedule_id: str | None = None) -> SchedulePlan:
        """Persist due work and recovery notices without running jobs or sending notices.

        The ordered candidates can include failures still waiting for retry.
        Replan after a restart or stale selection. Use an aware schedule time.
        """
        with model_job_lock(self.workspace), coordinator_lock(self.workspace / "scheduler"):
            at = self._scope(at, schedule_id)
            self._plan(at, schedule_id)
            return self._select(at, schedule_id)

    def run_plan(
        self,
        plan: SchedulePlan,
        *,
        stop_when_disabled: bool = False,
        stop_requested: Callable[[], bool] | None = None,
    ) -> list[dict[str, object]]:
        """Deliver pending notices and execute still-eligible jobs in this workspace.

        Return only outcomes of claimed work. Reject a plan from another workspace.
        A changed, paused, retried or completed candidate cannot authorize execution.
        """
        if plan.workspace != self.workspace.resolve():
            raise ValueError("plan belongs to another workspace")
        with model_job_lock(self.workspace), coordinator_lock(self.workspace / "scheduler"):
            self._scope(plan.at, plan.schedule_id)
            self.deliver_notices()
            return self._work(plan, stop_when_disabled, stop_requested)

    def _work(
        self,
        plan: SchedulePlan,
        stop_when_disabled: bool,
        stop_requested: Callable[[], bool] | None,
    ) -> list[dict[str, object]]:
        """Run one locked pass. Check cooperative stops between attempts."""
        outcomes = []
        for item in plan.items:
            if (stop_requested is not None and stop_requested()) or (
                stop_when_disabled and not self.running()
            ):
                break
            claimed = self._claim(item, plan)
            if claimed is not None:
                lease, spec = claimed
                outcomes.append(self._run(lease, spec, item.due.astimezone(UTC)))
        return outcomes

    def tick(
        self,
        at: datetime | None = None,
        schedule_id: str | None = None,
        *,
        stop_when_disabled: bool = False,
        stop_requested: Callable[[], bool] | None = None,
    ) -> list[dict[str, object]]:
        """Deliver notices, plan what is due by ``at`` and run each job this worker can lease.

        Args:
            at: Schedule time (default: the wall clock). Historical replay
                releases only observations up to each due instant.
            schedule_id: Only this schedule.
            stop_when_disabled: Stop between jobs once the loop is disabled.
            stop_requested: Stop between jobs once this returns true.

        Returns:
            One outcome per job this worker ran, skipped or failed.

        Raises:
            ValueError: ``at`` is naive or ``schedule_id`` is unknown.
            LockBusyError: another job holds this workspace's job lock (a
                ``RuntimeError``; nothing was run, so a later tick can retry).
        """
        # Retain both locks across the CLI's complete serial tick.
        with model_job_lock(self.workspace), coordinator_lock(self.workspace / "scheduler"):
            at = self._scope(at, schedule_id)
            self.deliver_notices()
            for key in self._plan(at, schedule_id):
                self._send(key)
            return self._work(self._select(at, schedule_id), stop_when_disabled, stop_requested)

    def _timeout_outcome(self, lease: Lease) -> dict[str, object]:
        """The outcome of an attempt the watchdog timed out (already recorded and notified)."""
        return {
            "occurrence_id": lease.occurrence_id,
            "state": "timeout",
            "code": "timeout",
            "attempt": lease.attempt,
            "error": f"attempt {lease.attempt} ran past max_runtime_seconds",
        }

    def _run(self, lease: Lease, spec: Schedule, due: datetime) -> dict[str, object]:
        """Execute one leased attempt and record its outcome, failure code and notice."""
        key = lease.occurrence_id
        # Recording the result is inside the lease and the handlers too, so a
        # failed final write is recorded, backed off and notified like a failed
        # training, and an interruption while recording still releases the lease.
        step: RetrainingCode = "train_failed" if isinstance(spec, ScheduleSpec) else "job_failed"
        try:
            with self._holding(lease, spec):
                try:
                    outcome = self._execute(key, spec, due)
                except ScheduledJobError as error:
                    if error.retryable:
                        raise
                    # A retry cannot fix it: record a final alert, not a backoff.
                    outcome = {
                        "state": "alert",
                        "code": "job_failed",
                        "error": failure_message(error, step, lease),
                    }
                step = "record_failed"
                recorded = self._finish(lease, spec, outcome)
        except LeaseLostError as error:
            if self._timed_out.is_set():
                return self._timeout_outcome(lease)
            return self._fail(lease, spec, str(error), "lease_lost")
        except Exception as error:  # recorded with a code, backed off and notified
            if self._timed_out.is_set():
                return self._timeout_outcome(lease)
            # Never the exception's message: it can quote customer values.
            return self._fail(lease, spec, failure_message(error, step, lease), step)
        except BaseException as error:
            # Interrupted (Ctrl-C, SystemExit): record the attempt and release the
            # lease now rather than leaving the job to wait for its lease to lapse.
            if not self._timed_out.is_set():
                self._fail(lease, spec, f"interrupted: {type(error).__name__}", step)
            raise
        if not recorded:
            if self._timed_out.is_set():
                return self._timeout_outcome(lease)
            message = f"lease on {key} (attempt {lease.attempt}) was lost before its result"
            lost = RetrainingNotice(
                event="failed",
                code="lease_lost",
                job_id=lease.schedule_id,
                run_id=key,
                attempt=lease.attempt,
                message=message,
            )
            return {
                "occurrence_id": key,
                "state": "lease_lost",
                "code": "lease_lost",
                "error": message,
                "notification_error": self._publish(lost),
            }
        result: dict[str, object] = {"occurrence_id": key, **outcome}
        undelivered = self._send_queued()
        if undelivered:
            result["notification_error"] = "; ".join(undelivered.values())
        return result

    def _outcome_notice(
        self, lease: Lease, spec: Schedule, outcome: dict[str, object]
    ) -> RetrainingNotice | None:
        """The notice for a recorded outcome: a completion, a skip or an alert; none otherwise."""
        metrics = {
            name: float(value)
            for name in ("labelled_rows", "new_labelled_rows", "min_samples")
            if isinstance(value := outcome.get(name), int | float)
        }
        what = "retrain" if isinstance(spec, ScheduleSpec) else spec.job.kind
        if outcome["state"] == "succeeded":
            return RetrainingNotice(
                event="completed",
                job_id=lease.schedule_id,
                run_id=lease.occurrence_id,
                attempt=lease.attempt,
                message=f"{what} completed",
                metrics=metrics,
            )
        if outcome["state"] == "alert":
            return RetrainingNotice(
                event="failed",
                code="job_failed",
                job_id=lease.schedule_id,
                run_id=lease.occurrence_id,
                attempt=lease.attempt,
                final=True,
                message=str(outcome["error"]),
            )
        if outcome["state"] == "skipped_min_samples":
            return RetrainingNotice(
                event="skipped",
                code="min_samples",
                job_id=lease.schedule_id,
                run_id=lease.occurrence_id,
                attempt=lease.attempt,
                message=str(outcome["reason"]),
                metrics=metrics,
            )
        if outcome["state"] == "skipped_no_data":
            return RetrainingNotice(
                event="skipped",
                code="no_new_data",
                job_id=lease.schedule_id,
                run_id=lease.occurrence_id,
                attempt=lease.attempt,
                message=str(outcome["reason"]),
            )
        return None
