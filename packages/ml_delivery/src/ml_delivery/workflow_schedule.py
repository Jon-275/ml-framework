"""Opt-in local daily submission of one verified historical revision."""

import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfoNotFoundError

from ml_adapters import workflow_schedules as store
from ml_adapters.workflow_ledger import Authorize
from ml_contracts.workflow import FitModel

from .schedule_calendar import first_due, next_due, occurrence_id
from .workflow import Receipt, Session, Workflow, _payload
from .workflow_execution import _key, _ports, stage_submission
from .workflow_spec import resolve


@dataclass(frozen=True)
class Calendar:
    """Project the explicit workflow definition onto the common DST rules."""

    starts_at: datetime
    timezone: str
    local_time: str
    identity: str

    @property
    def local_hour(self) -> int:
        """Return the declared wall-clock hour."""
        return int(self.local_time[:2])

    @property
    def local_minute(self) -> int:
        """Return the declared wall-clock minute."""
        return int(self.local_time[3:])

    def digest(self) -> str:
        """Identify this revision of the series."""
        return self.identity


def _now() -> datetime:
    """Use the worker clock for both planning and commit."""
    return datetime.now(UTC)


def _granted(path: Path) -> bool:
    """A private workspace alone does not permit scheduled submission."""
    return path.is_absolute() and os.environ.get("ML_WORKFLOW_SCHEDULE_WORKSPACE") == str(path)


def _grant(path: Path) -> Authorize:
    """Check both workspace identity and operator scope on every transaction."""
    if not _granted(path):
        raise PermissionError("Schedule access unavailable.")
    return lambda binding: _granted(path) and binding.workspace == _key(path)


def _receipt(item: store.Series, operation: str, name: str | None) -> Receipt:
    """Report dispatch counts without making a claim about completed analysis."""
    accepted = [event for event in item.history if event.job_id]
    last = accepted[-1] if accepted else None
    effective = item.stopped or item.started
    state = "stopped" if item.stopped else "registered"
    return Receipt(
        operation,
        item.config,
        "Check accepted jobs separately."
        if item.stopped
        else "Keep a permitted worker running and check the last job.",
        _payload(
            created_at=item.started.isoformat(),
            accepted=True,
            checkpoint=state,
            progress=0,
            effective=effective.isoformat(),
            state=state,
            stopped=bool(item.stopped),
            next_due=None if item.stopped else item.due.isoformat(),
            accepted_occurrences=len(accepted),
            last_accepted_occurrence=last.due.isoformat() if last else None,
            last_job_id=last.job_id if last else None,
            skipped=len(item.history) - len(accepted),
            missed=sum(event.state == "missed" for event in item.history),
            overlap=sum(event.state == "overlap" for event in item.history),
            cutoff=item.template.cutoff.isoformat(),
        ),
        request_id=name,
        schedule_id=item.schedule_id,
        evidence_status="pending",
        limitations=(
            "The schedule uses one frozen input revision. Check each job for completion.",
        ),
    )


def register(workflow: Workflow, *, request_id: str) -> Receipt:
    """Freeze the approved revision and explicitly opt in to daily submission."""
    path = workflow._session.workspace
    grant = _grant(path)
    design = workflow._design
    spec = design.spec()
    schedule = spec.execution.schedule
    if schedule is None or spec.mode != "fit_and_evaluate" or not isinstance(spec.model, FitModel):
        raise ValueError("Expected an explicit fit and evaluation schedule.")
    started = _now()
    calendar = Calendar(started, schedule.timezone, schedule.local_time, design.config_id)
    try:
        due = first_due(calendar)
    except ZoneInfoNotFoundError:
        raise ValueError("Schedule time zone unavailable.") from None
    if spec.data.cutoff > due:
        raise ValueError("Historical input unavailable at the first due instant.")
    document = design.document()
    del document["execution"]["schedule"]
    task = resolve(document)
    source = workflow._inputs.read(spec.data.source, "data")
    template = stage_submission(path, task, source, request_id)
    item = store.Series(
        schedule_id="s-" + uuid4().hex,
        config=design.config_id,
        calendar=schedule,
        template=template,
        config_bytes=sha256(task.canonical).hexdigest(),
        started=started,
        due=due,
    )
    return _receipt(store.register(path, item, grant), "schedule", request_id)


def stop(session: Session, *, schedule_id: str, request_id: str) -> Receipt:
    """Disable future acceptance. Already accepted jobs remain independently controllable."""
    path = session.workspace
    grant = _grant(path)
    item = store.stop(path, _key(path), schedule_id, request_id, _now(), grant)
    return _receipt(item, "stop-schedule", request_id)


def _list(path: Path) -> tuple[store.Series, ...]:
    """Unregistered and ungranted workers leave the workspace untouched."""
    if not _granted(path) or not path.exists():
        return ()
    return store.read(path, _key(path), _grant(path))


def status(
    session: Session, *, schedule_id: str | None = None, request_id: str | None = None
) -> Receipt | None:
    """Check exactly one selector without rereading the mutable source."""
    if (schedule_id is None) == (request_id is None):
        raise ValueError("Choose a single schedule or request ID.")
    for item in _list(session.workspace):
        if schedule_id == item.schedule_id or (
            request_id and request_id in (item.template.request_id, item.stop_id)
        ):
            return _receipt(item, "status", request_id)
    return None


def tick(session: Session, *, now: datetime | None = None) -> None:
    """Advance each due series under the operator's separate schedule grant."""
    path = session.workspace
    if now is not None and now.utcoffset() != timedelta(0):
        raise ValueError("Expected UTC worker time.")

    def clock() -> datetime:
        return now or _now()

    until = clock()
    for series in _list(path):
        item = series
        calendar = Calendar(
            item.started, item.calendar.timezone, item.calendar.local_time, item.schedule_id
        )
        while not item.stopped and item.due <= until:
            binding = None
            if clock() < item.due + timedelta(seconds=60):
                io = _ports(path, item.template.workspace)
                task = resolve(io.read("config.json", item.config_bytes), kind="json")
                source = io.read("source.csv", item.template.source)
                binding = stage_submission(path, task, source, occurrence_id(calendar, item.due))
            item = store.advance(
                path, item, next_due(item.due, calendar), binding, clock, _grant(path)
            )
